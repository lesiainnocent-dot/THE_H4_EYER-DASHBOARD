import calendar
import os
import re
import altair as alt
import pandas as pd
import streamlit as st
from supabase import create_client

st.set_page_config(page_title="THE H4 EYER — Trade Tracker", page_icon="📊", layout="wide")

MAX_ACCOUNTS = 100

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
df["profit"] = pd.to_numeric(df.get("profit", 0), errors="coerce").fillna(0.0)
df["raw_symbol"] = df.get("symbol", "UNKNOWN").astype(str)
df["clean_symbol"] = df["raw_symbol"].apply(normalize_symbol)

for col in ("balance", "equity", "lots", "open_price", "close_price"):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "currency" in df.columns:
    df["currency"] = df["currency"].fillna("").astype(str).str.strip()

df["account_tag"] = df.apply(build_account_tag, axis=1)

date_col = next(
    (c for c in ["close_time", "open_time", "created_at"] if c in df.columns and df[c].notna().any()),
    None,
)
df["dt"] = pd.to_datetime(df[date_col], errors="coerce", utc=True) if date_col else pd.Timestamp.utcnow()
df["dt"] = df["dt"].fillna(pd.Timestamp.utcnow())
df["month"] = df["dt"].dt.tz_convert(None).dt.to_period("M").astype(str)
df["year"] = df["dt"].dt.year
df["month_num"] = df["dt"].dt.month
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
min_date = account_df["dt"].dt.date.min()
max_date = account_df["dt"].dt.date.max()
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
    account_df = account_df[(account_df["dt"].dt.date >= start_d) & (account_df["dt"].dt.date <= end_d)].copy()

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

# --- Monthly Aggregation ---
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

# --- Bad-Month Alert Banner ---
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

# --- Top KPIs ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Net P&L", f"{currency_label}{scoped_df['profit'].sum():,.2f}")
c2.metric("This Month", f"{cur_pct:.2f}%", f"{currency_label}{cur_pnl:,.2f}")
c3.metric("Win Rate", f"{scoped_df['is_win'].mean() * 100:.1f}%", f"{len(scoped_df)} trades")
c4.metric("Profit Factor", calc_profit_factor(scoped_df["profit"]))
c5.metric("Max Closed DD", f"{currency_label}{calc_max_drawdown(scoped_df.sort_values('dt')['profit']):,.2f}")

# --- Accounts Breakdown ---
st.subheader(f"🏦 Accounts Breakdown (Up to {MAX_ACCOUNTS})")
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

# --- Best Pairs for Selected Month ---
st.subheader("🏆 Which Pair Is Better for You in a Given Month?")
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

# --- Seasonal Forecast ---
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

st.subheader(f"🔮 Next 12 Months Forecast — {selected_scope}")
st.dataframe(pd.DataFrame(forecast_rows), use_container_width=True, hide_index=True)

# --- Monthly Chart & Table ---
st.subheader("📅 Monthly History")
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
        "account_tag", "ticket", "raw_symbol", "clean_symbol", "order_type",
        "lots", "open_price", "close_price", "profit", "balance", "equity", "currency", "month",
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
