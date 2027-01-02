import calendar
import os
import re
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from supabase import create_client

st.set_page_config(page_title="THE H4 EYER — Performance Intelligence", page_icon="📊", layout="wide")

MAX_ACCOUNTS = 100
RECON_TOLERANCE = 0.01

# --- Feature Flags (Read-Only Analytics Layer) ---
DEFAULT_ENABLE_V2_ANALYTICS = True
DEFAULT_STRICT_CASHFLOW_FILTER = True
DEFAULT_PARTIAL_CLOSE_RECON = True
DEFAULT_FX_ROLLUP = False
DEFAULT_SHOW_LEGACY_EXPANDED = False

# --- Supabase Connection ---
SUPABASE_URL = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", os.getenv("SUPABASE_KEY", ""))

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error("Missing SUPABASE_URL or SUPABASE_KEY in Streamlit Secrets or environment variables.")
    st.stop()


@st.cache_resource
def get_supabase_client(url: str, key: str):
    return create_client(url, key)


supabase = get_supabase_client(SUPABASE_URL, SUPABASE_KEY)


# --- Normalize Broker Symbols ---
def normalize_symbol(raw: str) -> str:
    if not raw or not isinstance(raw, str):
        return "UNKNOWN"
    s = raw.upper().strip()
    s = re.sub(r"[/\-_\s]", "", s)
    s = re.sub(r"\.(PRO|RAW|ECN|STD|MINI|MICRO|CENT|A|B|C|I|M|S|Z)$", "", s)
    aliases = {
        "GOLD": "XAUUSD",
        "SILVER": "XAGUSD",
        "US30CASH": "US30",
        "WALLSTREET": "US30",
        "NAS100CASH": "NAS100",
        "NASDAQ100": "NAS100",
        "USTEC": "NAS100",
    }
    for key, val in aliases.items():
        if s.startswith(key):
            return val
    match = re.match(r"^([A-Z]{6})([A-Z0-9]*)$", s)
    if match:
        base, suffix = match.groups()
        if suffix in {"", "M", "C", "I", "R", "S", "Z", "PRO", "RAW", "ECN", "STD", "MINI", "MICRO", "CENT"}:
            return base
    return s


def build_account_tag(row: pd.Series) -> str:
    acc = row.get("account")
    srv = row.get("server")
    curr = row.get("currency")
    label = row.get("account_label")

    acc_part = ""
    if pd.notna(acc) and str(acc).strip():
        acc_str = str(acc).strip()
        acc_part = str(int(float(acc_str))) if re.match(r"^-?\d+(\.0+)?$", acc_str) else acc_str

    srv_part = str(srv).strip() if pd.notna(srv) and str(srv).strip() else ""
    curr_part = str(curr).strip().upper() if pd.notna(curr) and str(curr).strip() else ""
    label_part = str(label).strip() if pd.notna(label) and str(label).strip() else ""

    if acc_part:
        base = f"{acc_part} ({srv_part})" if srv_part else acc_part
        if curr_part:
            base = f"{base} [{curr_part}]"
        if label_part and label_part != acc_part:
            return f"{label_part} — {base}"
        return base

    if label_part:
        return f"{label_part} [{curr_part}]" if curr_part else label_part
    return "Unknown Account"


def calc_profit_factor(profits: pd.Series) -> str:
    if profits.empty:
        return "0.00"
    gross_win = float(profits[profits > 0].sum())
    gross_loss = abs(float(profits[profits < 0].sum()))
    if gross_loss == 0:
        return "∞" if gross_win > 0 else "0.00"
    return f"{gross_win / gross_loss:.2f}"


def calc_max_drawdown(profits: pd.Series) -> float:
    if profits.empty:
        return 0.0
    equity_curve = profits.cumsum()
    peaks = equity_curve.cummax()
    dd = equity_curve - peaks
    return float(dd.min())


def calc_consecutive_streak(wins: pd.Series, target_win: bool) -> int:
    best = 0
    cur = 0
    for val in wins.tolist():
        if bool(val) == target_win:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def calc_avg_recovery_weeks(wk_pnls: pd.Series) -> float:
    """Average ISO weeks needed to return to cumulative equity >= prior peak after a losing week."""
    if wk_pnls.empty:
        return np.nan
    eq = wk_pnls.cumsum().tolist()
    peak = 0.0
    in_dd = False
    dd_len = 0
    recoveries = []
    for val in eq:
        if val >= peak:
            if in_dd:
                recoveries.append(dd_len)
                in_dd = False
                dd_len = 0
            peak = val
        else:
            in_dd = True
            dd_len += 1
    return float(np.mean(recoveries)) if recoveries else np.nan


def add_period_returns(
    period_df: pd.DataFrame,
    order_cols: list[str],
    starting_balance: float,
    pnl_col: str = "net_pnl",
) -> pd.DataFrame:
    """Consistent compounding period return: Net P&L / (Starting Balance + Prior Realized P&L)."""
    if period_df.empty:
        out = period_df.copy()
        out["return_base"] = pd.Series(dtype=float)
        out["return_%"] = pd.Series(dtype=float)
        return out
    out = period_df.sort_values(order_cols).reset_index(drop=True).copy()
    prior_cum = out[pnl_col].cumsum().shift(1, fill_value=0.0)
    denom = starting_balance + prior_cum
    out["return_base"] = denom.round(2)
    out["return_%"] = np.where(denom > 0, (out[pnl_col] / denom) * 100.0, np.nan).round(2)
    return out


def has_partial_close_lineage(df: pd.DataFrame) -> bool:
    return any(col in df.columns for col in ("comment", "position_id", "root_ticket"))


def is_cashflow_row(row: pd.Series) -> bool:
    for col in ("status", "order_type", "event", "type", "comment"):
        if col in row.index and pd.notna(row[col]):
            txt = str(row[col]).upper().strip()
            if any(tok in txt for tok in ("BALANCE", "DEPOSIT", "WITHDRAW", "CREDIT", "CHARGEBACK", "BONUS")):
                return True
    order_type = str(row.get("order_type", "")).upper().strip()
    if order_type in {"BALANCE", "CREDIT", "DEPOSIT", "WITHDRAWAL"}:
        return True
    return False


def is_open_snapshot_row(row: pd.Series) -> bool:
    status = str(row.get("status", "")).lower().strip()
    event = str(row.get("event", "")).upper().strip()
    return status == "open" or event == "TRADE_OPEN"


def extract_canonical_chain_id(row: pd.Series) -> str:
    acc = str(row.get("account", "")).strip()
    ticket = str(row.get("ticket", "")).strip()
    comment = str(row.get("comment", "") or "")
    open_tm = str(row.get("open_time", "") or "")

    root_ticket = ticket
    match = re.search(r"from\s*#(\d+)", comment, flags=re.IGNORECASE)
    if match:
        root_ticket = match.group(1)

    if root_ticket and open_tm:
        return f"{acc}:{root_ticket}:{open_tm}"
    return f"{acc}:ticket:{ticket or row.get('id', '')}"


# --- Load Trades from Supabase (Paginated + Hygiene) ---
@st.cache_data(ttl=30)
def load_trades() -> pd.DataFrame:
    rows = []
    page_size = 1000
    start = 0
    while True:
        res = (
            supabase.table("trades")
            .select("*")
            .order("id", desc=True)
            .range(start, start + page_size - 1)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if "ticket" in df.columns:
        tickets = pd.to_numeric(df["ticket"], errors="coerce")
        df = df[~tickets.isin([0, 999999])]
    for col in ("status", "order_type", "event"):
        if col in df.columns:
            vals = df[col].astype(str).str.upper().str.strip()
            df = df[~vals.isin({"TEST", "TEST_OOB"})]

    return df.reset_index(drop=True)


# --- Sidebar Controls ---
st.sidebar.title("⚙️ Filters & Analytics")
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

df = load_trades()
st.title("📊 THE H4 EYER — Performance & Consistency Intelligence")

if df.empty:
    st.info("No live trades in `public.trades` yet. Once your first trade closes, stats will appear here.")
    st.stop()

# --- Normalize Columns ---
raw_profit = pd.to_numeric(df.get("profit", 0), errors="coerce").fillna(0.0)
comm = pd.to_numeric(df.get("commission", 0), errors="coerce").fillna(0.0) if "commission" in df.columns else 0.0
swap = pd.to_numeric(df.get("swap", 0), errors="coerce").fillna(0.0) if "swap" in df.columns else 0.0

df["gross_profit"] = raw_profit
df["profit"] = raw_profit + (comm if isinstance(comm, pd.Series) else 0.0) + (swap if isinstance(swap, pd.Series) else 0.0)
df["raw_symbol"] = df.get("symbol", "UNKNOWN").astype(str)
df["clean_symbol"] = df["raw_symbol"].apply(normalize_symbol)

for col in ("balance", "equity", "lots", "open_price", "close_price"):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "currency" in df.columns:
    df["currency"] = df["currency"].fillna("").astype(str).str.strip().str.upper()
else:
    df["currency"] = ""

df["account_tag"] = df.apply(build_account_tag, axis=1)
df["is_cashflow"] = df.apply(is_cashflow_row, axis=1)
df["is_open_snapshot"] = df.apply(is_open_snapshot_row, axis=1)
df["chain_id"] = df.apply(extract_canonical_chain_id, axis=1)

# Strict close_time guard (no silent fallback to open_time or created_at for closed trades)
if "close_time" in df.columns:
    raw_close_dt = pd.to_datetime(df["close_time"], errors="coerce", utc=True)
    df["has_close_time"] = raw_close_dt.notna() & (~df["is_open_snapshot"])
    df["close_dt_naive"] = raw_close_dt.dt.tz_convert(None)
else:
    df["has_close_time"] = False
    df["close_dt_naive"] = pd.NaT

# Filter timestamp for legacy/audit views only
fallback_col = next((c for c in ["close_time", "open_time", "created_at"] if c in df.columns and df[c].notna().any()), None)
df["dt_audit"] = pd.to_datetime(df[fallback_col], errors="coerce", utc=True) if fallback_col else pd.Timestamp.utcnow()
df["dt_audit"] = df["dt_audit"].fillna(pd.Timestamp.utcnow())
df["dt_audit_naive"] = df["dt_audit"].dt.tz_convert(None)
df["date_day_audit"] = df["dt_audit_naive"].dt.date
df["month"] = df["dt_audit_naive"].dt.to_period("M").astype(str)
df["is_win"] = df["profit"] > 0

# --- Account Filter ---
all_accounts = sorted(df["account_tag"].dropna().unique().tolist())
total_accounts = len(all_accounts)
accounts = all_accounts[:MAX_ACCOUNTS]

st.sidebar.caption(
    f"Showing first {MAX_ACCOUNTS} of {total_accounts} accounts."
    if total_accounts > MAX_ACCOUNTS
    else f"Tracked accounts: {total_accounts}/{MAX_ACCOUNTS}"
)

selected_account = st.sidebar.selectbox("MT4 Account", options=["All Accounts"] + accounts, index=0)
account_df = df.copy() if selected_account == "All Accounts" else df[df["account_tag"] == selected_account].copy()

if account_df.empty:
    st.warning(f"No trades found for **{selected_account}**.")
    st.stop()

# --- Date Range Filter ---
min_date = account_df["date_day_audit"].min()
max_date = account_df["date_day_audit"].max()
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
    account_df = account_df[(account_df["date_day_audit"] >= start_d) & (account_df["date_day_audit"] <= end_d)].copy()

if account_df.empty:
    st.warning("No trades found in the selected date range.")
    st.stop()

# --- Auto-Detect Balance, Equity & Currency ---
detected_balance = 1000.0
detected_equity = None
currency_label = "$"

if "balance" in account_df.columns and account_df["balance"].notna().any():
    detected_balance = float(account_df.loc[account_df["balance"].notna(), "balance"].iloc[0])
if "equity" in account_df.columns and account_df["equity"].notna().any():
    detected_equity = float(account_df.loc[account_df["equity"].notna(), "equity"].iloc[0])
if "currency" in account_df.columns:
    non_empty_curr = account_df.loc[account_df["currency"] != "", "currency"]
    if not non_empty_curr.empty:
        curr_code = non_empty_curr.iloc[0].upper()
        currency_label = "$" if curr_code == "USD" else f"{curr_code} "

curr_text = currency_label.strip() or "USD"
starting_balance = st.sidebar.number_input(
    f"Account Balance ({curr_text})",
    min_value=1.0,
    value=max(1.0, detected_balance),
    step=100.0,
)
if detected_equity is not None:
    st.sidebar.caption(f"Latest EA Equity: **{currency_label}{detected_equity:,.2f}**")

bad_month_pct = st.sidebar.number_input("Bad Month Alert (%)", max_value=-0.1, value=-7.0, step=0.5)
bad_month_amount = starting_balance * (bad_month_pct / 100.0)
st.sidebar.caption(f"Trigger threshold: **{currency_label}{bad_month_amount:,.2f}** / month")

# --- Per-Symbol Scope Toggle ---
symbols = sorted(account_df["clean_symbol"].unique().tolist())
selected_scope = st.sidebar.selectbox(
    "Seasonality / Symbol Scope",
    options=["All Symbols (Portfolio)"] + symbols,
    index=0,
)
scoped_df = (
    account_df.copy()
    if selected_scope == "All Symbols (Portfolio)"
    else account_df[account_df["clean_symbol"] == selected_scope].copy()
)

# --- V2 Controls ---
st.sidebar.divider()
st.sidebar.subheader("🧪 V2 Controls (Read-Only)")
enable_v2 = st.sidebar.checkbox("ENABLE_V2_ANALYTICS", value=DEFAULT_ENABLE_V2_ANALYTICS)
strict_cashflow = st.sidebar.checkbox("ENABLE_STRICT_CASHFLOW_FILTER", value=DEFAULT_STRICT_CASHFLOW_FILTER)
partial_recon = st.sidebar.checkbox("ENABLE_PARTIAL_CLOSE_RECON", value=DEFAULT_PARTIAL_CLOSE_RECON)
enable_fx_rollup = st.sidebar.checkbox("ENABLE_FX_ROLLUP", value=DEFAULT_FX_ROLLUP)
min_sample_trades = st.sidebar.number_input("Min Sample Trades (Rankings)", min_value=1, max_value=100, value=5, step=1)
min_sample_years = st.sidebar.number_input("Min Years (Consistency)", min_value=1, max_value=20, value=2, step=1)
show_legacy = st.sidebar.checkbox("Expand Legacy Sections", value=DEFAULT_SHOW_LEGACY_EXPANDED)

# --- Legacy Monthly Aggregation (for alert banner + reference) ---
monthly_legacy = (
    scoped_df.groupby("month", as_index=False)
    .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), wins=("is_win", "sum"))
    .sort_values("month")
)
monthly_legacy["win_rate"] = (monthly_legacy["wins"] / monthly_legacy["trades"].clip(lower=1) * 100).round(1)
monthly_legacy["return_pct"] = (monthly_legacy["net_pnl"] / starting_balance * 100).round(2)
monthly_legacy["status"] = monthly_legacy["return_pct"].apply(
    lambda x: "🚨 BAD MONTH" if x <= bad_month_pct else ("🟢 Positive" if x >= 0 else "🟡 Drawdown")
)

current_month_str = pd.Timestamp.utcnow().tz_localize(None).to_period("M").strftime("%Y-%m")
cur_row = monthly_legacy[monthly_legacy["month"] == current_month_str]
cur_pnl = float(cur_row["net_pnl"].iloc[0]) if not cur_row.empty else 0.0
cur_pct = float(cur_row["return_pct"].iloc[0]) if not cur_row.empty else 0.0

if cur_pct <= bad_month_pct:
    st.error(
        f"🚨 **BAD MONTH ALERT ({current_month_str} — {selected_account} / {selected_scope})**: "
        f"**{cur_pct:.2f}%** ({currency_label}{cur_pnl:,.2f}) breaches your **{bad_month_pct:.1f}%** limit."
    )
elif cur_pct <= bad_month_pct * 0.7:
    st.warning(
        f"⚠️ **Approaching Limit ({current_month_str} — {selected_account} / {selected_scope})**: "
        f"**{cur_pct:.2f}%** ({currency_label}{cur_pnl:,.2f}) — close to **{bad_month_pct:.1f}%**."
    )
else:
    st.success(
        f"✅ **{current_month_str} ({selected_account} / {selected_scope})**: "
        f"{cur_pct:.2f}% ({currency_label}{cur_pnl:,.2f}) — within risk limits."
    )

# =====================================================================
# PRIMARY INTERFACE: V2 ANALYTICS
# =====================================================================
if enable_v2:
    v2_raw = scoped_df.copy()
    excluded_cashflows = int(v2_raw["is_cashflow"].sum())
    excluded_open_snaps = int(v2_raw["is_open_snapshot"].sum())

    missing_close_df = v2_raw[
        (~v2_raw["is_cashflow"]) & (~v2_raw["is_open_snapshot"]) & (~v2_raw["has_close_time"])
    ].copy()
    if not missing_close_df.empty:
        st.warning(
            f"⏱️ **Missing `close_time` Excluded from Closed Performance:** "
            f"{len(missing_close_df)} record(s) (P&L: {currency_label}{missing_close_df['profit'].sum():,.2f}) "
            f"were flagged separately instead of falling back to `open_time` or `created_at`."
        )
        with st.expander("Inspect Records Missing `close_time`"):
            st.dataframe(missing_close_df, use_container_width=True, hide_index=True)

    if strict_cashflow:
        v2_clean = v2_raw[(~v2_raw["is_cashflow"]) & (~v2_raw["is_open_snapshot"]) & v2_raw["has_close_time"]].copy()
    else:
        v2_clean = v2_raw[v2_raw["has_close_time"]].copy()

    lineage_available = has_partial_close_lineage(v2_clean) and ("comment" in v2_clean.columns)
    partial_recon_active = bool(partial_recon and lineage_available and {"open_time", "close_time"}.issubset(v2_clean.columns))

    if not lineage_available:
        st.info(
            "ℹ️ **Partial-Close Reconciliation: UNVERIFIED** — `public.trades` has no `comment` or lineage column; "
            "partial-close adjustment is `$0.00` and rows are not merged."
        )

    if not v2_clean.empty:
        v2_clean["dt_naive"] = v2_clean["close_dt_naive"]
        v2_clean["date_day"] = v2_clean["dt_naive"].dt.date
        v2_clean["weekday_num"] = v2_clean["dt_naive"].dt.dayofweek
        v2_clean["weekday_name"] = v2_clean["dt_naive"].dt.day_name()
        v2_clean["is_weekday_mf"] = v2_clean["weekday_num"].isin([0, 1, 2, 3, 4])

        iso_cal = v2_clean["dt_naive"].dt.isocalendar()
        v2_clean["iso_year"] = iso_cal["year"].astype(int)
        v2_clean["iso_week"] = iso_cal["week"].astype(int)
        v2_clean["week_start"] = (v2_clean["dt_naive"] - pd.to_timedelta(v2_clean["weekday_num"], unit="D")).dt.date
        v2_clean["week_end"] = (v2_clean["dt_naive"] + pd.to_timedelta(6 - v2_clean["weekday_num"], unit="D")).dt.date
        v2_clean["week_label"] = v2_clean.apply(
            lambda r: f"{r['iso_year']}-W{r['iso_week']:02d} ({r['week_start']}..{r['week_end']})", axis=1
        )
        v2_clean["month"] = v2_clean["dt_naive"].dt.to_period("M").astype(str)
        v2_clean["year"] = v2_clean["dt_naive"].dt.year
        v2_clean["month_num"] = v2_clean["dt_naive"].dt.month

    weekend_rows = int((~v2_clean["is_weekday_mf"]).sum()) if not v2_clean.empty else 0

    if partial_recon_active and not v2_clean.empty:
        v2_trades = (
            v2_clean.sort_values("dt_naive")
            .groupby("chain_id", as_index=False)
            .agg(
                account_tag=("account_tag", "first"),
                currency=("currency", "first"),
                clean_symbol=("clean_symbol", "first"),
                raw_symbol=("raw_symbol", "first"),
                order_type=("order_type", "first") if "order_type" in v2_clean.columns else ("chain_id", "first"),
                lots=("lots", "sum") if "lots" in v2_clean.columns else ("profit", "count"),
                profit=("profit", "sum"),
                gross_profit=("gross_profit", "sum"),
                dt_naive=("dt_naive", "max"),
                date_day=("date_day", "max"),
                weekday_num=("weekday_num", "max"),
                weekday_name=("weekday_name", "max"),
                is_weekday_mf=("is_weekday_mf", "max"),
                iso_year=("iso_year", "max"),
                iso_week=("iso_week", "max"),
                week_label=("week_label", "max"),
                month=("month", "max"),
                year=("year", "max"),
                month_num=("month_num", "max"),
                legs=("profit", "count"),
            )
        )
        v2_trades["is_win"] = v2_trades["profit"] > 0
    else:
        v2_trades = v2_clean.copy()
        if not v2_trades.empty:
            v2_trades["legs"] = 1

    distinct_currencies = sorted([c for c in v2_trades["currency"].unique() if c]) if (not v2_trades.empty and "currency" in v2_trades.columns) else []
    multi_ccy_mixed = (selected_account == "All Accounts") and (len(distinct_currencies) > 1) and (not enable_fx_rollup)

    overall_pnl = float(v2_trades["profit"].sum()) if not v2_trades.empty else 0.0
    overall_cnt = int(len(v2_trades))

    daily_grp = (
        v2_trades.groupby("date_day", as_index=False).agg(net_pnl=("profit", "sum"), trades=("profit", "count"))
        if not v2_trades.empty
        else pd.DataFrame(columns=["date_day", "net_pnl", "trades"])
    )

    weekly_grp = (
        v2_trades.groupby("week_label", as_index=False)
        .agg(
            iso_year=("iso_year", "first"),
            iso_week=("iso_week", "first"),
            net_pnl=("profit", "sum"),
            trades=("profit", "count"),
            wins=("is_win", "sum"),
            gross_win=("profit", lambda s: float(s[s > 0].sum())),
            gross_loss=("profit", lambda s: abs(float(s[s < 0].sum()))),
            avg_win=("profit", lambda s: float(s[s > 0].mean()) if (s > 0).any() else np.nan),
            avg_loss=("profit", lambda s: float(s[s < 0].mean()) if (s < 0).any() else np.nan),
            max_dd=("profit", calc_max_drawdown),
        )
        if not v2_trades.empty
        else pd.DataFrame()
    )

    monthly_v2_grp = (
        v2_trades.groupby("month", as_index=False)
        .agg(
            net_pnl=("profit", "sum"),
            trades=("profit", "count"),
            wins=("is_win", "sum"),
            gross_win=("profit", lambda s: float(s[s > 0].sum())),
            gross_loss=("profit", lambda s: abs(float(s[s < 0].sum()))),
            avg_win=("profit", lambda s: float(s[s > 0].mean()) if (s > 0).any() else np.nan),
            avg_loss=("profit", lambda s: float(s[s < 0].mean()) if (s < 0).any() else np.nan),
            max_dd=("profit", calc_max_drawdown),
        )
        if not v2_trades.empty
        else pd.DataFrame()
    )

    # Consistent compounding period-specific returns across Daily, Weekly, and Monthly
    daily_grp = add_period_returns(daily_grp, ["date_day"], starting_balance)
    weekly_grp = add_period_returns(weekly_grp, ["iso_year", "iso_week"], starting_balance)
    monthly_v2_grp = add_period_returns(monthly_v2_grp, ["month"], starting_balance)

    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("V2 Net P&L", f"{currency_label}{overall_pnl:,.2f}")
    v2.metric("This Month", f"{cur_pct:.2f}%", f"{currency_label}{cur_pnl:,.2f}")
    v3.metric("Win Rate", f"{v2_trades['is_win'].mean() * 100:.1f}%" if not v2_trades.empty else "N/A", f"{overall_cnt} trades")
    v4.metric("Profit Factor", calc_profit_factor(v2_trades["profit"]) if not v2_trades.empty else "0.00")
    v5.metric(
        "Max Closed DD",
        f"{currency_label}{calc_max_drawdown(v2_trades.sort_values('dt_naive')['profit']):,.2f}" if not v2_trades.empty else f"{currency_label}0.00",
    )

    daily_pnl_sum = float(daily_grp["net_pnl"].sum()) if not daily_grp.empty else 0.0
    weekly_pnl_sum = float(weekly_grp["net_pnl"].sum()) if not weekly_grp.empty else 0.0
    monthly_pnl_sum = float(monthly_v2_grp["net_pnl"].sum()) if not monthly_v2_grp.empty else 0.0

    daily_cnt_sum = int(daily_grp["trades"].sum()) if not daily_grp.empty else 0
    weekly_cnt_sum = int(weekly_grp["trades"].sum()) if not weekly_grp.empty else 0
    monthly_cnt_sum = int(monthly_v2_grp["trades"].sum()) if not monthly_v2_grp.empty else 0

    recon_ok = (
        abs(overall_pnl - daily_pnl_sum) <= RECON_TOLERANCE
        and abs(overall_pnl - weekly_pnl_sum) <= RECON_TOLERANCE
        and abs(overall_pnl - monthly_pnl_sum) <= RECON_TOLERANCE
        and overall_cnt == daily_cnt_sum == weekly_cnt_sum == monthly_cnt_sum
    )

    if recon_ok:
        st.success(
            f"✅ **Reconciliation VERIFIED:** Overall, Daily, ISO Weekly, and Monthly P&L reconcile "
            f"({currency_label}{overall_pnl:,.2f} across {overall_cnt} records | "
            f"excluded cashflows: {excluded_cashflows}, open snapshots: {excluded_open_snaps}, "
            f"missing close_time: {len(missing_close_df)}, weekend rows: {weekend_rows})."
        )
    else:
        st.error(
            f"⚠️ **RECONCILIATION MISMATCH (UNVERIFIED):** "
            f"Overall={overall_pnl:,.2f} ({overall_cnt}) | Daily={daily_pnl_sum:,.2f} ({daily_cnt_sum}) | "
            f"Weekly={weekly_pnl_sum:,.2f} ({weekly_cnt_sum}) | Monthly={monthly_pnl_sum:,.2f} ({monthly_cnt_sum})."
        )

    if multi_ccy_mixed:
        st.warning(
            f"💱 **Multi-Currency Notice:** 'All Accounts' mixes currencies ({', '.join(distinct_currencies)}) "
            f"with `ENABLE_FX_ROLLUP` OFF. Filter to an individual account for currency-pure returns."
        )

    st.caption("Period Return % = Period Net P&L / (Starting Balance + Prior Realized P&L) across Daily, ISO Weekly, and Monthly reporting.")

    tab_daily, tab_weekly, tab_monthly, tab_pairs, tab_patterns, tab_behavior, tab_consistency, tab_forecast = st.tabs([
        "Daily (Mon–Fri)",
        "Weekly (ISO)",
        "Monthly",
        "Best/Weakest Pairs",
        "Patterns & Trend",
        "Behaviour",
        "Consistency Report",
        "12-Month Forecast",
    ])

    with tab_daily:
        st.subheader("Daily Performance Analysis (Monday–Friday Only)")
        mf_df = v2_trades[v2_trades["is_weekday_mf"]].copy() if not v2_trades.empty else pd.DataFrame()
        if weekend_rows > 0:
            st.caption(f"Excluded {weekend_rows} Saturday/Sunday record(s) from weekday rankings, consistency scores, and averages.")

        if mf_df.empty:
            st.info("No Monday–Friday closed trades with valid `close_time` in the selected filter.")
        else:
            daily_ret_map = dict(zip(daily_grp["date_day"], daily_grp["return_%"]))
            mf_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
            day_rows = []
            for d_name in mf_order:
                sub = mf_df[mf_df["weekday_name"] == d_name]
                cnt = int(len(sub))
                net = float(sub["profit"].sum()) if cnt else 0.0
                avg_pnl = float(sub["profit"].mean()) if cnt else np.nan
                d_rets = [daily_ret_map.get(d, np.nan) for d in sub["date_day"].unique()]
                d_rets_clean = [x for x in d_rets if pd.notna(x)]
                ret_pct = float(np.mean(d_rets_clean)) if d_rets_clean else np.nan
                wr = float(sub["is_win"].mean() * 100.0) if cnt else np.nan
                pf = calc_profit_factor(sub["profit"]) if cnt else "N/A"
                avg_w = float(sub.loc[sub["profit"] > 0, "profit"].mean()) if (sub["profit"] > 0).any() else np.nan
                avg_l = float(sub.loc[sub["profit"] < 0, "profit"].mean()) if (sub["profit"] < 0).any() else np.nan
                dd = calc_max_drawdown(sub.sort_values("dt_naive")["profit"]) if cnt else 0.0

                occ = sub.groupby("date_day")["profit"].sum() if cnt else pd.Series(dtype=float)
                win_days = int((occ > 0).sum())
                loss_days = int((occ < 0).sum())
                occ_total = win_days + loss_days
                win_day_rate = (win_days / occ_total * 100.0) if occ_total > 0 else np.nan

                if cnt < min_sample_trades:
                    rationale = f"N/A (n={cnt} < min {min_sample_trades})"
                elif net > 0 and pd.notna(win_day_rate) and win_day_rate >= 55:
                    rationale = f"Strong (profitable, {win_day_rate:.0f}% win days, n={cnt})"
                elif net < 0 and pd.notna(win_day_rate) and win_day_rate <= 45:
                    rationale = f"Weak (net loss, {win_day_rate:.0f}% win days, n={cnt})"
                else:
                    rationale = f"Mixed (n={cnt})"

                day_rows.append({
                    "weekday": d_name,
                    "net_pnl": round(net, 2),
                    "avg_pnl": round(avg_pnl, 2) if pd.notna(avg_pnl) else np.nan,
                    "avg_period_return_%": round(ret_pct, 2) if pd.notna(ret_pct) else np.nan,
                    "trades": cnt,
                    "win_rate_%": round(wr, 1) if pd.notna(wr) else np.nan,
                    "profit_factor": pf,
                    "avg_win": round(avg_w, 2) if pd.notna(avg_w) else np.nan,
                    "avg_loss": round(avg_l, 2) if pd.notna(avg_l) else np.nan,
                    "max_closed_dd": round(dd, 2),
                    "win_days": win_days,
                    "loss_days": loss_days,
                    "day_win_rate_%": round(win_day_rate, 1) if pd.notna(win_day_rate) else np.nan,
                    "classification_rationale": rationale,
                })

            day_table = pd.DataFrame(day_rows)
            eligible_days = day_table[day_table["trades"] >= min_sample_trades]

            d1, d2, d3, d4 = st.columns(4)
            if not eligible_days.empty:
                best_d = eligible_days.sort_values("net_pnl", ascending=False).iloc[0]
                worst_d = eligible_days.sort_values("net_pnl", ascending=True).iloc[0]
                cons_pos = eligible_days.sort_values(["day_win_rate_%", "net_pnl"], ascending=[False, False]).iloc[0]
                cons_neg = eligible_days.sort_values(["day_win_rate_%", "net_pnl"], ascending=[True, True]).iloc[0]
                d1.success(f"**BEST TRADING DAY:** {best_d['weekday']} ({currency_label}{best_d['net_pnl']:,.2f}, n={best_d['trades']})")
                d2.error(f"**WORST TRADING DAY:** {worst_d['weekday']} ({currency_label}{worst_d['net_pnl']:,.2f}, n={worst_d['trades']})")
                d3.info(f"**Most Consistent Profitable:** {cons_pos['weekday']} ({cons_pos['day_win_rate_%']:.0f}% win days)")
                d4.warning(f"**Most Consistently Unprofitable:** {cons_neg['weekday']} ({cons_neg['day_win_rate_%']:.0f}% win days)")
            else:
                st.info(f"Insufficient sample size (min {min_sample_trades} trades/day) for Best/Worst weekday badges — N/A.")

            st.dataframe(day_table, use_container_width=True, hide_index=True)

            st.markdown("#### Daily Period Return Ledger (Compounding Base)")
            st.dataframe(daily_grp.sort_values("date_day", ascending=False), use_container_width=True, hide_index=True)

    with tab_weekly:
        st.subheader("Weekly Performance Analysis (ISO Monday–Sunday)")
        if weekly_grp.empty:
            st.info("No weekly records in selected filter.")
        else:
            w_df = weekly_grp.copy()
            w_df["win_rate_%"] = (w_df["wins"] / w_df["trades"].clip(lower=1) * 100).round(1)
            w_df["profit_factor"] = w_df.apply(
                lambda r: "∞" if r["gross_loss"] == 0 and r["gross_win"] > 0 else ("0.00" if r["gross_loss"] == 0 else f"{r['gross_win']/r['gross_loss']:.2f}"),
                axis=1,
            )
            w_df["outcome"] = np.where(w_df["net_pnl"] > 0, "WIN", np.where(w_df["net_pnl"] < 0, "LOSS", "FLAT"))

            win_weeks = int((w_df["net_pnl"] > 0).sum())
            loss_weeks = int((w_df["net_pnl"] < 0).sum())
            best_w = w_df.sort_values("net_pnl", ascending=False).iloc[0]
            worst_w = w_df.sort_values("net_pnl", ascending=True).iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            k1.success(f"**BEST WEEK:** {best_w['week_label']} ({currency_label}{best_w['net_pnl']:,.2f})")
            k2.error(f"**WORST WEEK:** {worst_w['week_label']} ({currency_label}{worst_w['net_pnl']:,.2f})")
            k3.metric("Winning Weeks", win_weeks)
            k4.metric("Losing Weeks", loss_weeks)

            st.dataframe(
                w_df[["week_label", "net_pnl", "return_base", "return_%", "trades", "win_rate_%", "profit_factor", "max_dd", "avg_win", "avg_loss", "outcome"]].sort_values("week_label", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

    with tab_monthly:
        st.subheader("Monthly Performance & Cross-Year Consistency")
        if monthly_v2_grp.empty:
            st.info("No monthly records in selected filter.")
        else:
            m2 = monthly_v2_grp.copy()
            m2["win_rate_%"] = (m2["wins"] / m2["trades"].clip(lower=1) * 100).round(1)
            m2["profit_factor"] = m2.apply(
                lambda r: "∞" if r["gross_loss"] == 0 and r["gross_win"] > 0 else ("0.00" if r["gross_loss"] == 0 else f"{r['gross_win']/r['gross_loss']:.2f}"),
                axis=1,
            )
            m2["result"] = np.where(m2["net_pnl"] > 0, "WIN", np.where(m2["net_pnl"] < 0, "LOSS", "FLAT"))
            st.dataframe(
                m2[["month", "net_pnl", "return_base", "return_%", "trades", "win_rate_%", "profit_factor", "max_dd", "avg_win", "avg_loss", "result"]].sort_values("month", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

    with tab_pairs:
        st.subheader("Best & Weakest Pair Ranking (Sample-Gated)")
        if v2_trades.empty:
            st.info("No closed trades with valid `close_time` in selected filter.")
        else:
            p_month = st.selectbox(
                "Calendar Month",
                options=list(range(1, 13)),
                index=pd.Timestamp.utcnow().month - 1,
                format_func=lambda m: calendar.month_name[m],
                key="v2_pair_month",
            )
            pm_df = v2_trades[v2_trades["month_num"] == p_month]
            if pm_df.empty:
                st.info(f"No trades in {calendar.month_name[p_month]}.")
            else:
                rows_p = []
                for sym, g in pm_df.groupby("clean_symbol"):
                    cnt = int(len(g))
                    yrs = int(g["year"].nunique())
                    net = float(g["profit"].sum())
                    wr = float(g["is_win"].mean() * 100.0)
                    pf = calc_profit_factor(g["profit"])
                    dd = calc_max_drawdown(g.sort_values("dt_naive")["profit"])
                    sufficient = cnt >= min_sample_trades
                    status_txt = f"N/A (n={cnt} < {min_sample_trades})" if not sufficient else ("Strong" if net > 0 else "Weak")
                    rows_p.append({
                        "symbol": sym,
                        "net_pnl": round(net, 2),
                        "win_rate_%": round(wr, 1) if sufficient else np.nan,
                        "profit_factor": pf if sufficient else "N/A",
                        "trades": cnt,
                        "max_closed_dd": round(dd, 2),
                        "years_seen": yrs,
                        "classification_rationale": f"{status_txt} (PF={pf}, {yrs} yr{'s' if yrs != 1 else ''})",
                    })
                st.dataframe(pd.DataFrame(rows_p).sort_values("net_pnl", ascending=False), use_container_width=True, hide_index=True)

    with tab_patterns:
        st.subheader("Recurring Losing Patterns & Performance Trend")
        if v2_trades.empty:
            st.info("No trades available.")
        else:
            ordered_p = v2_trades.sort_values("dt_naive").reset_index(drop=True)
            if len(ordered_p) >= max(4, min_sample_trades * 2):
                mid = len(ordered_p) // 2
                fh_avg = float(ordered_p.iloc[:mid]["profit"].mean())
                sh_avg = float(ordered_p.iloc[mid:]["profit"].mean())
                trend_lbl = "Improving" if sh_avg > fh_avg else ("Declining" if sh_avg < fh_avg else "Flat")
                st.info(f"**Over-Time Trend ({trend_lbl}):** First half avg = {currency_label}{fh_avg:,.2f} → Second half avg = {currency_label}{sh_avg:,.2f}.")
            else:
                st.info("**Over-Time Trend:** N/A (insufficient trades).")

            losses_df = v2_trades[v2_trades["profit"] < 0].sort_values("profit")
            total_loss_abs = abs(float(losses_df["profit"].sum()))
            top5_loss_share = (abs(float(losses_df.head(5)["profit"].sum())) / total_loss_abs * 100.0) if total_loss_abs > 0 else np.nan
            if pd.notna(top5_loss_share):
                st.info(f"**Loss Structure:** Top 5 worst trades account for **{top5_loss_share:.1f}%** of total losses.")

            sym_contrib = (
                v2_trades.groupby("clean_symbol", as_index=False)
                .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), win_rate=("is_win", lambda s: round(float(s.mean() * 100), 1)))
                .sort_values("net_pnl", ascending=False)
            )
            st.dataframe(sym_contrib, use_container_width=True, hide_index=True)

    with tab_behavior:
        st.subheader("Trading Behaviour, Holding Time & Recovery")
        if v2_trades.empty:
            st.info("No trades available.")
        else:
            rec_wks = calc_avg_recovery_weeks(weekly_grp.sort_values(["iso_year", "iso_week"])["net_pnl"]) if not weekly_grp.empty else np.nan
            st.write(f"**Avg Recovery After Losing Week:** {f'{rec_wks:.1f} weeks' if pd.notna(rec_wks) else 'N/A'}")
            if {"open_time", "close_time"}.issubset(v2_clean.columns):
                ot = pd.to_datetime(v2_clean["open_time"], errors="coerce", utc=True)
                ct = pd.to_datetime(v2_clean["close_time"], errors="coerce", utc=True)
                hold_hrs = (ct - ot).dt.total_seconds() / 3600.0
                valid_h = hold_hrs.notna() & (hold_hrs >= 0)
                if valid_h.any():
                    win_hold = hold_hrs[valid_h & (v2_clean["profit"] > 0)].mean()
                    loss_hold = hold_hrs[valid_h & (v2_clean["profit"] < 0)].mean()
                    st.write(
                        f"**Avg Holding Time:** Winners = {f'{win_hold:.1f}h' if pd.notna(win_hold) else 'N/A'} | "
                        f"Losers = {f'{loss_hold:.1f}h' if pd.notna(loss_hold) else 'N/A'}"
                    )
                else:
                    st.write("**Avg Holding Time:** N/A")

    with tab_consistency:
        st.subheader("Trading Consistency Report")
        if v2_trades.empty:
            st.info("No closed trades available.")
        else:
            ordered_trades = v2_trades.sort_values("dt_naive")
            avg_win_v2 = float(ordered_trades.loc[ordered_trades["profit"] > 0, "profit"].mean()) if (ordered_trades["profit"] > 0).any() else np.nan
            avg_loss_v2 = float(ordered_trades.loc[ordered_trades["profit"] < 0, "profit"].mean()) if (ordered_trades["profit"] < 0).any() else np.nan
            rep_rows = [
                {"metric": "Average Risk-to-Reward (Actual SL)", "value": "N/A (no initial SL/risk records)"},
                {"metric": "Average Winning Trade", "value": f"{currency_label}{avg_win_v2:,.2f}" if pd.notna(avg_win_v2) else "N/A"},
                {"metric": "Average Losing Trade", "value": f"{currency_label}{avg_loss_v2:,.2f}" if pd.notna(avg_loss_v2) else "N/A"},
                {"metric": "Profit Factor", "value": calc_profit_factor(ordered_trades["profit"])},
                {"metric": "Win Rate (%)", "value": f"{ordered_trades['is_win'].mean() * 100:.1f}%"},
                {"metric": "Maximum Closed Drawdown", "value": f"{currency_label}{calc_max_drawdown(ordered_trades['profit']):,.2f}"},
                {"metric": "Maximum Equity Drawdown", "value": "N/A (no tick/equity snapshots)"},
                {"metric": "Consecutive Winning Trades", "value": str(calc_consecutive_streak(ordered_trades["is_win"], True))},
                {"metric": "Consecutive Losing Trades", "value": str(calc_consecutive_streak(ordered_trades["is_win"], False))},
                {"metric": "Partial-Close Lineage", "value": "VERIFIED" if lineage_available else "UNVERIFIED (no comment/lineage column)"},
            ]
            st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

    with tab_forecast:
        st.subheader("12-Month Forecast (Actual vs. Seasonal vs. Projection)")
        if v2_trades.empty:
            st.info("No closed trades available.")
        else:
            my_v2 = v2_trades.groupby(["year", "month_num"], as_index=False).agg(net_pnl=("profit", "sum"), trades=("profit", "count"))
            start_p = pd.Timestamp.utcnow().tz_localize(None).to_period("M")
            fc_v2 = []
            for off in range(12):
                p = start_p + off
                sub = my_v2[my_v2["month_num"] == p.month]
                yrs = int(sub["year"].nunique()) if not sub.empty else 0
                hist_avg = float(sub["net_pnl"].mean()) if not sub.empty else np.nan
                fc_v2.append({
                    "target_month": str(p),
                    "season": calendar.month_abbr[p.month],
                    "seasonal_years": yrs,
                    "seasonal_avg_pnl": round(hist_avg, 2) if pd.notna(hist_avg) else np.nan,
                    "statistical_projection_note": "N/A (insufficient sample)" if yrs < min_sample_years else f"Indicative ({yrs}-yr sample)",
                })
            st.dataframe(pd.DataFrame(fc_v2), use_container_width=True, hide_index=True)

# =====================================================================
# LEGACY DASHBOARD (PRESERVED IN COLLAPSIBLE EXPANDER)
# =====================================================================
with st.expander("🗂️ Legacy Dashboard (Original Views & Raw Trade Journal)", expanded=(show_legacy or not enable_v2)):
    st.caption("Original dashboard calculations and tables preserved unchanged for auditability.")
    lc1, lc2, lc3, lc4, lc5 = st.columns(5)
    lc1.metric("Total Net P&L (Legacy)", f"{currency_label}{scoped_df['profit'].sum():,.2f}")
    lc2.metric("This Month", f"{cur_pct:.2f}%", f"{currency_label}{cur_pnl:,.2f}")
    lc3.metric("Win Rate", f"{scoped_df['is_win'].mean() * 100:.1f}%", f"{len(scoped_df)} trades")
    lc4.metric("Profit Factor", calc_profit_factor(scoped_df["profit"]))
    lc5.metric("Max Closed DD", f"{currency_label}{calc_max_drawdown(scoped_df.sort_values('dt_audit_naive')['profit']):,.2f}")

    st.subheader(f"🏦 Accounts Breakdown (Up to {MAX_ACCOUNTS})")
    account_summary = (
        df.sort_values("dt_audit_naive", ascending=False)
        .groupby("account_tag", as_index=False)
        .agg(
            trades=("profit", "count"),
            wins=("is_win", "sum"),
            net_pnl=("profit", "sum"),
            latest_balance=("balance", "first"),
            latest_equity=("equity", "first"),
            currency=("currency", "first"),
            last_trade=("dt_audit_naive", "first"),
        )
    )
    account_summary["win_rate_%"] = (account_summary["wins"] / account_summary["trades"].clip(lower=1) * 100).round(1)
    account_summary["net_pnl"] = account_summary["net_pnl"].round(2)
    account_summary = account_summary.sort_values("net_pnl", ascending=False).head(MAX_ACCOUNTS)
    st.dataframe(account_summary, use_container_width=True, hide_index=True)

    st.subheader("📅 Monthly History (Legacy)")
    metric_mode = st.radio("Chart Metric", ["Return (%)", f"Net P&L ({curr_text})"], horizontal=True)
    y_col = "return_pct" if metric_mode == "Return (%)" else "net_pnl"
    y_title = "Return (%)" if metric_mode == "Return (%)" else f"Net P&L ({curr_text})"
    y_min = min(0.0, float(monthly_legacy[y_col].min())) if not monthly_legacy.empty else 0.0
    y_max = max(0.0, float(monthly_legacy[y_col].max())) if not monthly_legacy.empty else 0.0
    pad = max(1.0, (y_max - y_min) * 0.15)
    chart = (
        alt.Chart(monthly_legacy)
        .mark_bar()
        .encode(
            x=alt.X("month:N", sort=None, title="Month"),
            y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(domain=[y_min - pad, y_max + pad])),
            color=alt.condition(f"datum.{y_col} >= 0", alt.value("#22c55e"), alt.value("#ef4444")),
            tooltip=["month", "trades", "win_rate", "return_pct", "net_pnl", "status"],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(monthly_legacy.sort_values("month", ascending=False), use_container_width=True, hide_index=True)

    st.subheader("🧾 Trade Journal (Raw + Normalized Symbols)")
    cols = [
        c
        for c in [
            "account_tag", "ticket", "chain_id", "raw_symbol", "clean_symbol", "order_type",
            "lots", "open_price", "close_price", "gross_profit", "profit", "balance", "equity", "currency", "month",
        ]
        if c in scoped_df.columns
    ]
    journal_df = scoped_df[cols]
    st.dataframe(journal_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Filtered Trades (CSV)",
        data=journal_df.to_csv(index=False).encode("utf-8"),
        file_name=f"h4_eyer_trades_{selected_scope.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )
