import calendar
import os
import re
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from supabase import create_client

st.set_page_config(page_title="THE H4 EYER — Trade Tracker", page_icon="📊", layout="wide")

MAX_ACCOUNTS = 100
RECON_TOLERANCE = 0.01

# --- Feature Flags (Read-Only Analytics Layer) ---
DEFAULT_ENABLE_V2_ANALYTICS = True
DEFAULT_STRICT_CASHFLOW_FILTER = True
DEFAULT_PARTIAL_CLOSE_RECON = True
DEFAULT_FX_ROLLUP = False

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
st.sidebar.title("⚙️ Risk & Filter Settings")
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

df = load_trades()
st.title("📊 THE H4 EYER — Performance, Seasonality & Best Pairs")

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

date_col = next(
    (c for c in ["close_time", "open_time", "created_at"] if c in df.columns and df[c].notna().any()),
    None,
)
df["dt"] = pd.to_datetime(df[date_col], errors="coerce", utc=True) if date_col else pd.Timestamp.utcnow()
df["dt"] = df["dt"].fillna(pd.Timestamp.utcnow())
df["dt_naive"] = df["dt"].dt.tz_convert(None)
df["date_day"] = df["dt_naive"].dt.date
df["weekday_num"] = df["dt_naive"].dt.dayofweek  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
df["weekday_name"] = df["dt_naive"].dt.day_name()
df["is_weekday_mf"] = df["weekday_num"].isin([0, 1, 2, 3, 4])

iso_cal = df["dt_naive"].dt.isocalendar()
df["iso_year"] = iso_cal["year"].astype(int)
df["iso_week"] = iso_cal["week"].astype(int)
df["week_start"] = (df["dt_naive"] - pd.to_timedelta(df["weekday_num"], unit="D")).dt.date
df["week_end"] = (df["dt_naive"] + pd.to_timedelta(6 - df["weekday_num"], unit="D")).dt.date
df["week_label"] = df.apply(lambda r: f"{r['iso_year']}-W{r['iso_week']:02d} ({r['week_start']}..{r['week_end']})", axis=1)

df["month"] = df["dt_naive"].dt.to_period("M").astype(str)
df["year"] = df["dt_naive"].dt.year
df["month_num"] = df["dt_naive"].dt.month
df["is_win"] = df["profit"] > 0

df["is_cashflow"] = df.apply(is_cashflow_row, axis=1)
df["is_open_snapshot"] = df.apply(is_open_snapshot_row, axis=1)
df["chain_id"] = df.apply(extract_canonical_chain_id, axis=1)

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
min_date = account_df["date_day"].min()
max_date = account_df["date_day"].max()
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
    account_df = account_df[(account_df["date_day"] >= start_d) & (account_df["date_day"] <= end_d)].copy()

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
    "Seasonality Scope",
    options=["All Symbols (Portfolio)"] + symbols,
    index=0,
)
scoped_df = (
    account_df.copy()
    if selected_scope == "All Symbols (Portfolio)"
    else account_df[account_df["clean_symbol"] == selected_scope].copy()
)

# --- V2 Feature Flags & Sample Gates ---
st.sidebar.divider()
st.sidebar.subheader("🧪 V2 Analytics Controls (Read-Only)")
enable_v2 = st.sidebar.checkbox("ENABLE_V2_ANALYTICS", value=DEFAULT_ENABLE_V2_ANALYTICS)
strict_cashflow = st.sidebar.checkbox("ENABLE_STRICT_CASHFLOW_FILTER", value=DEFAULT_STRICT_CASHFLOW_FILTER)
partial_recon = st.sidebar.checkbox("ENABLE_PARTIAL_CLOSE_RECON", value=DEFAULT_PARTIAL_CLOSE_RECON)
enable_fx_rollup = st.sidebar.checkbox("ENABLE_FX_ROLLUP", value=DEFAULT_FX_ROLLUP)
min_sample_trades = st.sidebar.number_input("Min Sample Trades (Rankings)", min_value=1, max_value=100, value=5, step=1)
min_sample_years = st.sidebar.number_input("Min Years (Consistency)", min_value=1, max_value=20, value=2, step=1)

# --- Legacy Monthly Aggregation (Preserved Untouched) ---
monthly = (
    scoped_df.groupby("month", as_index=False)
    .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), wins=("is_win", "sum"))
    .sort_values("month")
)
monthly["win_rate"] = (monthly["wins"] / monthly["trades"].clip(lower=1) * 100).round(1)
monthly["return_pct"] = (monthly["net_pnl"] / starting_balance * 100).round(2)
monthly["status"] = monthly["return_pct"].apply(
    lambda x: "🚨 BAD MONTH" if x <= bad_month_pct else ("🟢 Positive" if x >= 0 else "🟡 Drawdown")
)

# --- Bad-Month Alert Banner (Legacy) ---
current_month_str = pd.Timestamp.utcnow().tz_localize(None).to_period("M").strftime("%Y-%m")
cur_row = monthly[monthly["month"] == current_month_str]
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

# --- Legacy Top KPIs ---
st.caption("Legacy Summary (Preserved)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Net P&L", f"{currency_label}{scoped_df['profit'].sum():,.2f}")
c2.metric("This Month", f"{cur_pct:.2f}%", f"{currency_label}{cur_pnl:,.2f}")
c3.metric("Win Rate", f"{scoped_df['is_win'].mean() * 100:.1f}%", f"{len(scoped_df)} trades")
c4.metric("Profit Factor", calc_profit_factor(scoped_df["profit"]))
c5.metric("Max Closed DD", f"{currency_label}{calc_max_drawdown(scoped_df.sort_values('dt')['profit']):,.2f}")

# =====================================================================
# V2 ANALYTICS LAYER (READ-ONLY, RECONCILED, MON-FRI TRADING DAYS)
# =====================================================================
if enable_v2:
    st.divider()
    st.header("🧠 V2 Analytics — Performance & Consistency Intelligence (Read-Only)")

    v2_raw = scoped_df.copy()
    excluded_cashflows = int(v2_raw["is_cashflow"].sum())
    excluded_open_snaps = int(v2_raw["is_open_snapshot"].sum())
    weekend_rows = int((~v2_raw["is_weekday_mf"]).sum())

    if strict_cashflow:
        v2_clean = v2_raw[~v2_raw["is_cashflow"] & ~v2_raw["is_open_snapshot"]].copy()
    else:
        v2_clean = v2_raw.copy()

    # Optional partial-close chain reconciliation (preserves raw records in journal)
    if partial_recon and not v2_clean.empty:
        has_open_close = {"open_time", "close_time"}.issubset(v2_clean.columns)
        if has_open_close:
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
            v2_trades["legs"] = 1
    else:
        v2_trades = v2_clean.copy()
        v2_trades["legs"] = 1

    # Multi-currency hygiene check
    distinct_currencies = sorted([c for c in v2_trades["currency"].unique() if c]) if "currency" in v2_trades.columns else []
    multi_ccy_mixed = (selected_account == "All Accounts") and (len(distinct_currencies) > 1) and (not enable_fx_rollup)

    # Reconciliation checks: Overall vs Daily vs Weekly vs Monthly
    overall_pnl = float(v2_trades["profit"].sum()) if not v2_trades.empty else 0.0
    overall_cnt = int(len(v2_trades))

    daily_grp = (
        v2_trades.groupby("date_day", as_index=False)
        .agg(net_pnl=("profit", "sum"), trades=("profit", "count"))
    ) if not v2_trades.empty else pd.DataFrame(columns=["date_day", "net_pnl", "trades"])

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
    ) if not v2_trades.empty else pd.DataFrame()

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
    ) if not v2_trades.empty else pd.DataFrame()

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
            f"✅ **V2 Reconciliation VERIFIED:** Overall, Daily, ISO Weekly, and Monthly P&L all match "
            f"({currency_label}{overall_pnl:,.2f} across {overall_cnt} canonical records; "
            f"excluded cashflows: {excluded_cashflows}, open snapshots: {excluded_open_snaps}, weekend rows: {weekend_rows})."
        )
    else:
        st.error(
            f"⚠️ **V2 RECONCILIATION MISMATCH (UNVERIFIED):** "
            f"Overall={overall_pnl:,.2f} ({overall_cnt}) | Daily={daily_pnl_sum:,.2f} ({daily_cnt_sum}) | "
            f"Weekly={weekly_pnl_sum:,.2f} ({weekly_cnt_sum}) | Monthly={monthly_pnl_sum:,.2f} ({monthly_cnt_sum})."
        )

    if multi_ccy_mixed:
        st.warning(
            f"💱 **Multi-Currency Notice:** 'All Accounts' includes mixed currencies ({', '.join(distinct_currencies)}) "
            f"and `ENABLE_FX_ROLLUP` is OFF. Combined totals are shown for auditability only; inspect individual accounts for currency-pure returns."
        )

    # Tabs for V2 Analytics
    tab_daily, tab_weekly, tab_monthly, tab_pairs, tab_patterns, tab_behavior, tab_consistency, tab_forecast = st.tabs([
        "V2 Daily (Mon–Fri)",
        "V2 Weekly (ISO)",
        "V2 Monthly",
        "V2 Best/Weakest Pairs",
        "V2 Patterns",
        "V2 Behaviour",
        "V2 Consistency Report",
        "V2 12-Month Forecast",
    ])

    # --- 1. V2 Daily Performance (Monday–Friday ONLY) ---
    with tab_daily:
        st.subheader("V2 Daily Performance Analysis (Monday–Friday Only)")
        mf_df = v2_trades[v2_trades["is_weekday_mf"]].copy()
        if weekend_rows > 0:
            st.caption(f"Excluded {weekend_rows} Saturday/Sunday record(s) from Mon–Fri rankings, consistency scores, and trading-day averages.")

        if mf_df.empty:
            st.info("No Monday–Friday trades in the current filter.")
        else:
            mf_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
            day_rows = []
            for d_name in mf_order:
                sub = mf_df[mf_df["weekday_name"] == d_name]
                cnt = int(len(sub))
                net = float(sub["profit"].sum()) if cnt else 0.0
                avg_pnl = float(sub["profit"].mean()) if cnt else np.nan
                ret_pct = (net / starting_balance * 100.0) if starting_balance > 0 else np.nan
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

                day_rows.append({
                    "weekday": d_name,
                    "net_pnl": round(net, 2),
                    "avg_pnl": round(avg_pnl, 2) if pd.notna(avg_pnl) else np.nan,
                    "return_%": round(ret_pct, 2) if pd.notna(ret_pct) else np.nan,
                    "trades": cnt,
                    "win_rate_%": round(wr, 1) if pd.notna(wr) else np.nan,
                    "profit_factor": pf,
                    "avg_win": round(avg_w, 2) if pd.notna(avg_w) else np.nan,
                    "avg_loss": round(avg_l, 2) if pd.notna(avg_l) else np.nan,
                    "max_closed_dd": round(dd, 2),
                    "win_days": win_days,
                    "loss_days": loss_days,
                    "day_win_rate_%": round(win_day_rate, 1) if pd.notna(win_day_rate) else np.nan,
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
                st.info(f"Insufficient sample size (min {min_sample_trades} trades/day) for Best/Worst weekday badges — showing N/A.")

            st.dataframe(day_table, use_container_width=True, hide_index=True)

            # Individual Date Inspector & Year-over-Year Comparison
            st.markdown("#### Inspect Individual Date & Year-over-Year Weekday Comparison")
            avail_dates = sorted(mf_df["date_day"].unique().tolist(), reverse=True)
            pick_date = st.selectbox("Select trading date (Mon–Fri)", options=avail_dates)
            day_detail = mf_df[mf_df["date_day"] == pick_date]
            st.write(f"**{pick_date} ({day_detail['weekday_name'].iloc[0]}):** {len(day_detail)} trades | Net P&L: {currency_label}{day_detail['profit'].sum():,.2f}")
            st.dataframe(
                day_detail[[c for c in ["account_tag", "clean_symbol", "order_type", "lots", "profit", "dt_naive"] if c in day_detail.columns]],
                use_container_width=True,
                hide_index=True,
            )

            yoy_day = (
                mf_df.groupby(["year", "weekday_name"], as_index=False)
                .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), wins=("is_win", "sum"))
            )
            yoy_day["win_rate_%"] = (yoy_day["wins"] / yoy_day["trades"].clip(lower=1) * 100).round(1)
            st.dataframe(yoy_day.sort_values(["year", "weekday_name"]), use_container_width=True, hide_index=True)

    # --- 2. V2 Weekly Performance (ISO Mon–Sun) ---
    with tab_weekly:
        st.subheader("V2 Weekly Performance Analysis (ISO Monday–Sunday)")
        if weekly_grp.empty:
            st.info("No weekly records in selected filter.")
        else:
            w_df = weekly_grp.copy()
            w_df["win_rate_%"] = (w_df["wins"] / w_df["trades"].clip(lower=1) * 100).round(1)
            w_df["return_%"] = (w_df["net_pnl"] / starting_balance * 100).round(2)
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
                w_df[["week_label", "net_pnl", "return_%", "trades", "win_rate_%", "profit_factor", "max_dd", "avg_win", "avg_loss", "outcome"]].sort_values("week_label", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

            pick_week = st.selectbox("Inspect ISO Week", options=sorted(w_df["week_label"].unique().tolist(), reverse=True))
            wk_trades = v2_trades[v2_trades["week_label"] == pick_week]
            st.dataframe(
                wk_trades[[c for c in ["date_day", "weekday_name", "clean_symbol", "order_type", "lots", "profit"] if c in wk_trades.columns]],
                use_container_width=True,
                hide_index=True,
            )

    # --- 3. V2 Monthly Performance ---
    with tab_monthly:
        st.subheader("V2 Monthly Performance & Cross-Year Consistency")
        if monthly_v2_grp.empty:
            st.info("No monthly records in selected filter.")
        else:
            m2 = monthly_v2_grp.copy()
            m2["win_rate_%"] = (m2["wins"] / m2["trades"].clip(lower=1) * 100).round(1)
            m2["return_%"] = (m2["net_pnl"] / starting_balance * 100).round(2)
            m2["profit_factor"] = m2.apply(
                lambda r: "∞" if r["gross_loss"] == 0 and r["gross_win"] > 0 else ("0.00" if r["gross_loss"] == 0 else f"{r['gross_win']/r['gross_loss']:.2f}"),
                axis=1,
            )
            m2["result"] = np.where(m2["net_pnl"] > 0, "WIN", np.where(m2["net_pnl"] < 0, "LOSS", "FLAT"))

            cal_m = (
                v2_trades.assign(month_num=v2_trades["dt_naive"].dt.month)
                .groupby(["month_num", "year"], as_index=False)["profit"].sum()
            )
            cal_summary = (
                cal_m.groupby("month_num", as_index=False)
                .agg(years=("year", "nunique"), pos_years=("profit", lambda s: int((s > 0).sum())), avg_pnl=("profit", "mean"))
            )
            cal_summary["month_name"] = cal_summary["month_num"].apply(lambda m: calendar.month_name[int(m)])
            cal_summary["consistency_%"] = (cal_summary["pos_years"] / cal_summary["years"].clip(lower=1) * 100).round(1)
            cal_summary["eligible"] = cal_summary["years"] >= min_sample_years

            elig_m = cal_summary[cal_summary["eligible"]]
            if not elig_m.empty:
                bm = elig_m.sort_values("avg_pnl", ascending=False).iloc[0]
                wm = elig_m.sort_values("avg_pnl", ascending=True).iloc[0]
                c_b, c_w = st.columns(2)
                c_b.success(f"**BEST MONTH (≥{min_sample_years} yrs):** {bm['month_name']} ({bm['pos_years']}/{bm['years']} yrs positive, avg {currency_label}{bm['avg_pnl']:,.2f})")
                c_w.error(f"**WORST MONTH (≥{min_sample_years} yrs):** {wm['month_name']} ({wm['pos_years']}/{wm['years']} yrs positive, avg {currency_label}{wm['avg_pnl']:,.2f})")
            else:
                st.info(f"Insufficient multi-year history (< {min_sample_years} yrs) for Best/Worst month badges — showing N/A.")

            st.dataframe(m2.sort_values("month", ascending=False), use_container_width=True, hide_index=True)
            st.markdown("#### Cross-Year Calendar Month Consistency")
            st.dataframe(cal_summary[["month_name", "years", "pos_years", "consistency_%", "avg_pnl", "eligible"]], use_container_width=True, hide_index=True)

    # --- 4. V2 Best & Weakest Pair Analysis ---
    with tab_pairs:
        st.subheader("V2 Best & Weakest Pair Ranking (Sample-Gated)")
        p_month = st.selectbox(
            "V2 Calendar Month",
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
                ret = (net / starting_balance * 100.0) if starting_balance > 0 else np.nan
                wr = float(g["is_win"].mean() * 100.0)
                pf = calc_profit_factor(g["profit"])
                dd = calc_max_drawdown(g.sort_values("dt_naive")["profit"])
                sufficient = cnt >= min_sample_trades
                rows_p.append({
                    "symbol": sym,
                    "net_pnl": round(net, 2),
                    "avg_return_%": round(ret, 2) if sufficient else np.nan,
                    "win_rate_%": round(wr, 1) if sufficient else np.nan,
                    "profit_factor": pf if sufficient else "N/A",
                    "trades": cnt,
                    "max_closed_dd": round(dd, 2),
                    "years_seen": yrs,
                    "status": "RANKED" if sufficient else f"N/A (Insufficient data < {min_sample_trades})",
                })
            p_tbl = pd.DataFrame(rows_p).sort_values("net_pnl", ascending=False)
            ranked = p_tbl[p_tbl["trades"] >= min_sample_trades]
            if not ranked.empty:
                st.success(f"**Strongest ({calendar.month_name[p_month]}):** {ranked.iloc[0]['symbol']} ({currency_label}{ranked.iloc[0]['net_pnl']:,.2f}, n={ranked.iloc[0]['trades']})")
                if len(ranked) > 1 and ranked.iloc[-1]["net_pnl"] < 0:
                    st.error(f"**Weakest ({calendar.month_name[p_month]}):** {ranked.iloc[-1]['symbol']} ({currency_label}{ranked.iloc[-1]['net_pnl']:,.2f}, n={ranked.iloc[-1]['trades']})")
            else:
                st.warning(f"No pair meets the minimum sample size of {min_sample_trades} trades in {calendar.month_name[p_month]} — N/A.")
            st.dataframe(p_tbl, use_container_width=True, hide_index=True)

    # --- 5. V2 Winning & Losing Patterns ---
    with tab_patterns:
        st.subheader("V2 Winning & Losing Pattern Diagnostics")
        if v2_trades.empty:
            st.info("No trades available.")
        else:
            losses_df = v2_trades[v2_trades["profit"] < 0].sort_values("profit")
            total_loss_abs = abs(float(losses_df["profit"].sum()))
            top5_loss_share = (abs(float(losses_df.head(5)["profit"].sum())) / total_loss_abs * 100.0) if total_loss_abs > 0 else np.nan
            loss_driver = (
                "Tail-loss driven (few large losses)" if (pd.notna(top5_loss_share) and top5_loss_share >= 50.0)
                else ("Distributed / frequent smaller losses" if pd.notna(top5_loss_share) else "N/A")
            )
            st.info(f"**Loss Structure:** {loss_driver} — top 5 worst trades account for **{top5_loss_share:.1f}%** of total losses." if pd.notna(top5_loss_share) else "**Loss Structure:** N/A (no losing trades).")

            sym_contrib = (
                v2_trades.groupby("clean_symbol", as_index=False)
                .agg(trades=("profit", "count"), net_pnl=("profit", "sum"), win_rate=("is_win", lambda s: round(float(s.mean() * 100), 1)))
                .sort_values("net_pnl", ascending=False)
            )
            st.markdown("#### Symbol Contribution to Overall P&L")
            st.dataframe(sym_contrib, use_container_width=True, hide_index=True)

            st.markdown("#### Recurring Losing Weekdays (Mon–Fri)")
            mf_loss_days = (
                v2_trades[v2_trades["is_weekday_mf"]]
                .groupby("weekday_name", as_index=False)
                .agg(trades=("profit", "count"), loss_trades=("profit", lambda s: int((s < 0).sum())), net_pnl=("profit", "sum"))
            )
            st.dataframe(mf_loss_days.sort_values("net_pnl"), use_container_width=True, hide_index=True)

    # --- 6. V2 Behaviour & Rule Consistency ---
    with tab_behavior:
        st.subheader("V2 Trading Behaviour & Concentration Metrics")
        if v2_trades.empty:
            st.info("No trades available.")
        else:
            wins_s = v2_trades[v2_trades["profit"] > 0]["profit"].sort_values(ascending=False)
            losses_s = v2_trades[v2_trades["profit"] < 0]["profit"].sort_values(ascending=True)
            tot_win = float(wins_s.sum())
            tot_loss = abs(float(losses_s.sum()))

            top5_win_pct = (float(wins_s.head(5).sum()) / tot_win * 100.0) if tot_win > 0 else np.nan
            top10_win_pct = (float(wins_s.head(10).sum()) / tot_win * 100.0) if tot_win > 0 else np.nan
            top5_loss_pct = (abs(float(losses_s.head(5).sum())) / tot_loss * 100.0) if tot_loss > 0 else np.nan
            top10_loss_pct = (abs(float(losses_s.head(10).sum())) / tot_loss * 100.0) if tot_loss > 0 else np.nan

            active_mf_days = max(1, int(v2_trades[v2_trades["is_weekday_mf"]]["date_day"].nunique()))
            active_weeks = max(1, int(v2_trades["week_label"].nunique()))
            trades_per_mf_day = len(v2_trades[v2_trades["is_weekday_mf"]]) / active_mf_days
            trades_per_week = len(v2_trades) / active_weeks

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Top 5 Profit Share", f"{top5_win_pct:.1f}%" if pd.notna(top5_win_pct) else "N/A")
            b2.metric("Top 10 Profit Share", f"{top10_win_pct:.1f}%" if pd.notna(top10_win_pct) else "N/A")
            b3.metric("Top 5 Loss Share", f"{top5_loss_pct:.1f}%" if pd.notna(top5_loss_pct) else "N/A")
            b4.metric("Top 10 Loss Share", f"{top10_loss_pct:.1f}%" if pd.notna(top10_loss_pct) else "N/A")

            st.write(f"**Avg Trades / Mon–Fri Day:** {trades_per_mf_day:.2f} | **Avg Trades / ISO Week:** {trades_per_week:.2f}")
            st.caption("Note: Statistical frequency/seasonality summaries do not prove causation.")

            # Holding time (if open_time & close_time both exist)
            if {"open_time", "close_time"}.issubset(v2_clean.columns):
                ot = pd.to_datetime(v2_clean["open_time"], errors="coerce", utc=True)
                ct = pd.to_datetime(v2_clean["close_time"], errors="coerce", utc=True)
                hold_hrs = (ct - ot).dt.total_seconds() / 3600.0
                valid_h = hold_hrs.notna() & (hold_hrs >= 0)
                if valid_h.any():
                    win_hold = hold_hrs[valid_h & (v2_clean["profit"] > 0)].mean()
                    loss_hold = hold_hrs[valid_h & (v2_clean["profit"] < 0)].mean()
                    st.write(
                        f"**Avg Holding Time:** Winners = {win_hold:.1f}h" if pd.notna(win_hold) else "**Avg Holding Time:** Winners = N/A",
                        "|",
                        f"Losers = {loss_hold:.1f}h" if pd.notna(loss_hold) else "Losers = N/A",
                    )
                else:
                    st.write("**Avg Holding Time:** N/A")
            else:
                st.write("**Avg Holding Time:** N/A")

            # Rolling 4 / 8 / 12 week performance
            if not weekly_grp.empty:
                wk_sorted = weekly_grp.sort_values(["iso_year", "iso_week"]).reset_index(drop=True)
                roll_rows = []
                for win_n in (4, 8, 12):
                    if len(wk_sorted) >= win_n:
                        sub_w = wk_sorted.tail(win_n)
                        roll_rows.append({
                            "window": f"Last {win_n} weeks",
                            "net_pnl": round(float(sub_w["net_pnl"].sum()), 2),
                            "trades": int(sub_w["trades"].sum()),
                            "win_weeks": int((sub_w["net_pnl"] > 0).sum()),
                        })
                    else:
                        roll_rows.append({"window": f"Last {win_n} weeks", "net_pnl": np.nan, "trades": 0, "win_weeks": 0})
                st.dataframe(pd.DataFrame(roll_rows), use_container_width=True, hide_index=True)

    # --- 7. V2 Trading Consistency Report ---
    with tab_consistency:
        st.subheader("V2 Trading Consistency Report")
        ordered_trades = v2_trades.sort_values("dt_naive")
        avg_win_v2 = float(ordered_trades.loc[ordered_trades["profit"] > 0, "profit"].mean()) if (ordered_trades["profit"] > 0).any() else np.nan
        avg_loss_v2 = float(ordered_trades.loc[ordered_trades["profit"] < 0, "profit"].mean()) if (ordered_trades["profit"] < 0).any() else np.nan
        max_con_w = calc_consecutive_streak(ordered_trades["is_win"], True) if not ordered_trades.empty else 0
        max_con_l = calc_consecutive_streak(ordered_trades["is_win"], False) if not ordered_trades.empty else 0
        max_wk_dd = float(weekly_grp["max_dd"].min()) if not weekly_grp.empty else 0.0
        max_mo_dd = float(monthly_v2_grp["max_dd"].min()) if not monthly_v2_grp.empty else 0.0

        rep_rows = [
            {"metric": "Average Risk-to-Reward (Actual SL)", "value": "N/A (no initial SL/risk records)"},
            {"metric": "Average Winning Trade", "value": f"{currency_label}{avg_win_v2:,.2f}" if pd.notna(avg_win_v2) else "N/A"},
            {"metric": "Average Losing Trade", "value": f"{currency_label}{avg_loss_v2:,.2f}" if pd.notna(avg_loss_v2) else "N/A"},
            {"metric": "Profit Factor", "value": calc_profit_factor(ordered_trades["profit"])},
            {"metric": "Win Rate (%)", "value": f"{ordered_trades['is_win'].mean() * 100:.1f}%" if not ordered_trades.empty else "N/A"},
            {"metric": "Maximum Closed Drawdown", "value": f"{currency_label}{calc_max_drawdown(ordered_trades['profit']):,.2f}"},
            {"metric": "Maximum Equity Drawdown", "value": "N/A (no tick/equity snapshots)"},
            {"metric": "Max Weekly Closed DD", "value": f"{currency_label}{max_wk_dd:,.2f}"},
            {"metric": "Max Monthly Closed DD", "value": f"{currency_label}{max_mo_dd:,.2f}"},
            {"metric": "Consecutive Winning Trades", "value": str(max_con_w)},
            {"metric": "Consecutive Losing Trades", "value": str(max_con_l)},
        ]
        st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

    # --- 8. V2 12-Month Forecast (Evidence-Tiered) ---
    with tab_forecast:
        st.subheader("V2 12-Month Forecast (Historical vs. Seasonal vs. Projection)")
        st.caption("Projections are statistical summaries of available history — not guaranteed future returns.")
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
                "actual_historical_status": "Observed" if not my_v2[(my_v2["year"] == p.year) & (my_v2["month_num"] == p.month)].empty else "Future / None",
                "seasonal_years": yrs,
                "seasonal_avg_pnl": round(hist_avg, 2) if pd.notna(hist_avg) else np.nan,
                "statistical_projection_note": "N/A (insufficient sample)" if yrs < min_sample_years else f"Indicative ({yrs}-yr sample)",
            })
        st.dataframe(pd.DataFrame(fc_v2), use_container_width=True, hide_index=True)

# =====================================================================
# LEGACY SECTIONS (PRESERVED SIDE BY SIDE)
# =====================================================================
st.divider()
st.subheader(f"🏦 Accounts Breakdown (Up to {MAX_ACCOUNTS}) — Legacy")
account_summary = (
    df.sort_values("dt", ascending=False)
    .groupby("account_tag", as_index=False)
    .agg(
        trades=("profit", "count"),
        wins=("is_win", "sum"),
        net_pnl=("profit", "sum"),
        latest_balance=("balance", "first"),
        latest_equity=("equity", "first"),
        currency=("currency", "first"),
        last_trade=("dt", "first"),
    )
)
account_summary["win_rate_%"] = (account_summary["wins"] / account_summary["trades"].clip(lower=1) * 100).round(1)
account_summary["net_pnl"] = account_summary["net_pnl"].round(2)
account_summary = account_summary.sort_values("net_pnl", ascending=False).head(MAX_ACCOUNTS)
st.dataframe(
    account_summary[
        ["account_tag", "trades", "win_rate_%", "net_pnl", "latest_balance", "latest_equity", "currency", "last_trade"]
    ],
    use_container_width=True,
    hide_index=True,
)

# --- Best Pairs for Selected Month (Legacy) ---
st.subheader("🏆 Which Pair Is Better for You in a Given Month? — Legacy")
pick_month = st.selectbox(
    "Choose calendar month to rank your pairs",
    options=list(range(1, 13)),
    index=pd.Timestamp.utcnow().month - 1,
    format_func=lambda m: calendar.month_name[m],
)

month_trades = account_df[account_df["month_num"] == pick_month]
if month_trades.empty:
    st.info(f"No historical trades recorded in **{calendar.month_name[pick_month]}** yet.")
else:
    pair_month = (
        month_trades.groupby("clean_symbol", as_index=False)
        .agg(
            trades=("profit", "count"),
            years_seen=("year", "nunique"),
            net_pnl=("profit", "sum"),
            wins=("is_win", "sum"),
        )
    )
    pair_month["win_rate_%"] = (pair_month["wins"] / pair_month["trades"].clip(lower=1) * 100).round(1)
    pair_month["return_%"] = (pair_month["net_pnl"] / starting_balance * 100).round(2)
    pair_month["verdict"] = pair_month["return_%"].apply(
        lambda x: "🔥 Best" if x > 0 else ("🚨 Avoid" if x <= bad_month_pct else "⚠️ Caution")
    )
    pair_month = pair_month.sort_values("net_pnl", ascending=False)

    best_row = pair_month.iloc[0]
    worst_row = pair_month.iloc[-1]
    b1, b2 = st.columns(2)
    b1.success(
        f"**Best in {calendar.month_name[pick_month]}:** {best_row['clean_symbol']} "
        f"({best_row['return_%']:.2f}%, {best_row['win_rate_%']:.1f}% WR)"
    )
    if len(pair_month) > 1 and worst_row["net_pnl"] < 0:
        b2.error(
            f"**Weakest in {calendar.month_name[pick_month]}:** {worst_row['clean_symbol']} "
            f"({worst_row['return_%']:.2f}%, {worst_row['win_rate_%']:.1f}% WR)"
        )
    st.dataframe(pair_month, use_container_width=True, hide_index=True)

# --- Seasonal Forecast (Legacy) ---
monthly_year = (
    scoped_df.groupby(["year", "month_num"], as_index=False)
    .agg(net_pnl=("profit", "sum"), trades=("profit", "count"))
)
monthly_year["return_pct"] = (monthly_year["net_pnl"] / starting_balance) * 100.0
monthly_year["is_bad"] = monthly_year["return_pct"] <= bad_month_pct

seasonality = (
    monthly_year.groupby("month_num", as_index=False)
    .agg(years_seen=("year", "nunique"), bad_years=("is_bad", "sum"), avg_return_pct=("return_pct", "mean"))
)
seasonality["bad_rate_pct"] = (seasonality["bad_years"] / seasonality["years_seen"].clip(lower=1)) * 100.0

start_period = pd.Timestamp.utcnow().tz_localize(None).to_period("M")
forecast_rows = []
for offset in range(12):
    p = start_period + offset
    match = seasonality[seasonality["month_num"] == p.month]
    if not match.empty:
        r = match.iloc[0]
        yrs = int(r["years_seen"])
        bad_yrs = int(r["bad_years"])
        rate = float(r["bad_rate_pct"])
        avg_ret = float(r["avg_return_pct"])
        risk = (
            "🚨 High Risk" if (yrs >= 2 and rate >= 50.0)
            else ("⚠️ Watch" if (bad_yrs >= 1 or avg_ret <= bad_month_pct * 0.5) else "✅ Normal")
        )
        forecast_rows.append({
            "target_month": str(p),
            "season": calendar.month_abbr[p.month],
            "risk": risk,
            "bad_history": f"{bad_yrs}/{yrs} yrs ({rate:.0f}%)",
            "avg_return_%": round(avg_ret, 2),
            "confidence": "Multi-year" if yrs >= 2 else "1-yr sample",
        })
    else:
        forecast_rows.append({
            "target_month": str(p),
            "season": calendar.month_abbr[p.month],
            "risk": "▫️ No data",
            "bad_history": "0/0 yrs",
            "avg_return_%": 0.0,
            "confidence": "No history",
        })

st.subheader(f"🔮 Next 12 Months Forecast — {selected_scope} (Legacy)")
st.dataframe(pd.DataFrame(forecast_rows), use_container_width=True, hide_index=True)

# --- Monthly Chart & Table (Legacy) ---
st.subheader("📅 Monthly History — Legacy")
metric_mode = st.radio("Chart Metric", ["Return (%)", f"Net P&L ({curr_text})"], horizontal=True)
y_col = "return_pct" if metric_mode == "Return (%)" else "net_pnl"
y_title = "Return (%)" if metric_mode == "Return (%)" else f"Net P&L ({curr_text})"

y_min = min(0.0, float(monthly[y_col].min())) if not monthly.empty else 0.0
y_max = max(0.0, float(monthly[y_col].max())) if not monthly.empty else 0.0
pad = max(1.0, (y_max - y_min) * 0.15)

chart = (
    alt.Chart(monthly)
    .mark_bar()
    .encode(
        x=alt.X("month:N", sort=None, title="Month"),
        y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(domain=[y_min - pad, y_max + pad])),
        color=alt.condition(f"datum.{y_col} >= 0", alt.value("#22c55e"), alt.value("#ef4444")),
        tooltip=["month", "trades", "win_rate", "return_pct", "net_pnl", "status"],
    )
    .properties(height=320)
)
st.altair_chart(chart, use_container_width=True)
st.dataframe(monthly.sort_values("month", ascending=False), use_container_width=True, hide_index=True)

# --- Raw Trade Journal + Export ---
st.subheader("🧾 Trade Journal (Normalized Symbols)")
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
