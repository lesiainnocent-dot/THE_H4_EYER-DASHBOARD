import calendar
import os
import re
import pandas as pd
import streamlit as st
from supabase import create_client

st.set_page_config(page_title="THE H4 EYER — Trade Tracker", page_icon="📊", layout="wide")

# --- Supabase Connection ---
SUPABASE_URL = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", os.getenv("SUPABASE_KEY", ""))

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error("Missing SUPABASE_URL or SUPABASE_KEY in Streamlit Secrets.")
    st.stop()

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


# --- Normalize Broker Symbols ---
def normalize_symbol(raw: str) -> str:
    if not raw or not isinstance(raw, str):
        return "UNKNOWN"
    s = raw.upper().strip()
    # Strip separators like EUR/USD, EUR-USD, EUR_USD
    s = re.sub(r"[/\-_\s]", "", s)
    # Strip common broker suffixes (.pro, .raw, .ecn, .c, .i, _i, etc.)
    s = re.sub(r"\.(PRO|RAW|ECN|STD|MINI|MICRO|CENT|A|B|C|I|M|S|Z)$", "", s)
    # Map common gold/silver/index aliases
    aliases = {
        "GOLD": "XAUUSD",
        "SILVER": "XAGUSD",
        "US30CASH": "US30",
        "WALLSTREET": "US30",
        "NAS100CASH": "NAS100",
        "USTEC": "NAS100",
    }
    for key, val in aliases.items():
        if s.startswith(key):
            return val
    # If it starts with a standard 6-letter FX/metal pair + trailing broker letter (e.g. EURUSDm, XAUUSDc)
    match = re.match(r"^([A-Z]{6})([A-Z0-9]*)$", s)
    if match:
        base, suffix = match.groups()
        # Only strip short broker suffixes like m, c, i, r, pro, raw, ecn, micro
        if suffix in {"", "M", "C", "I", "R", "S", "Z", "PRO", "RAW", "ECN", "STD", "MINI", "MICRO", "CENT"}:
            return base
    return s


# --- Sidebar Controls ---
st.sidebar.title("⚙️ Risk & Filter Settings")
starting_balance = st.sidebar.number_input("Account Balance ($)", min_value=1.0, value=1000.0, step=100.0)
bad_month_pct = st.sidebar.number_input("Bad Month Alert (%)", max_value=-0.1, value=-7.0, step=0.5)
bad_month_amount = starting_balance * (bad_month_pct / 100.0)
st.sidebar.caption(f"Trigger threshold: **${bad_month_amount:,.2f}** / month")

if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()


# --- Load Trades from Supabase ---
@st.cache_data(ttl=30)
def load_trades():
    res = supabase.table("trades").select("*").order("id", desc=True).execute()
    return pd.DataFrame(res.data)


df = load_trades()
st.title("📊 THE H4 EYER — Performance, Seasonality & Best Pairs")

if df.empty:
    st.info("No trades in `public.trades` yet. Once your first trade closes, stats will appear here.")
    st.stop()

# --- Normalize Columns ---
df["profit"] = pd.to_numeric(df.get("profit", 0), errors="coerce").fillna(0.0)
df["raw_symbol"] = df.get("symbol", "UNKNOWN").astype(str)
df["clean_symbol"] = df["raw_symbol"].apply(normalize_symbol)

date_col = next(
    (c for c in ["close_time", "open_time", "created_at"] if c in df.columns and df[c].notna().any()),
    None,
)
df["dt"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.Timestamp.utcnow()
df["dt"] = df["dt"].fillna(pd.Timestamp.utcnow())
df["month"] = df["dt"].dt.to_period("M").astype(str)
df["year"] = df["dt"].dt.year
df["month_num"] = df["dt"].dt.month
df["is_win"] = df["profit"] > 0

# --- Per-Symbol Scope Toggle ---
symbols = sorted(df["clean_symbol"].unique().tolist())
selected_scope = st.sidebar.selectbox("Seasonality Scope", options=["All Symbols (Portfolio)"] + symbols, index=0)
scoped_df = df.copy() if selected_scope == "All Symbols (Portfolio)" else df[df["clean_symbol"] == selected_scope].copy()

if scoped_df.empty:
    st.warning(f"No trades found for **{selected_scope}**.")
    st.stop()

# --- Monthly Aggregation (Scoped) ---
monthly = (
    scoped_df.groupby("month", as_index=False)
    .agg(trades=("ticket", "count"), net_pnl=("profit", "sum"), wins=("is_win", "sum"))
    .sort_values("month")
)
monthly["win_rate"] = (monthly["wins"] / monthly["trades"] * 100).round(1)
monthly["return_pct"] = (monthly["net_pnl"] / starting_balance * 100).round(2)
monthly["status"] = monthly["return_pct"].apply(
    lambda x: "🚨 BAD MONTH" if x <= bad_month_pct else ("🟢 Positive" if x >= 0 else "🟡 Drawdown")
)

# --- Bad-Month Alert Banner ---
current_month_str = pd.Timestamp.utcnow().to_period("M").strftime("%Y-%m")
cur_row = monthly[monthly["month"] == current_month_str]
cur_pnl = float(cur_row["net_pnl"].iloc[0]) if not cur_row.empty else 0.0
cur_pct = float(cur_row["return_pct"].iloc[0]) if not cur_row.empty else 0.0

if cur_pct <= bad_month_pct:
    st.error(
        f"🚨 **BAD MONTH ALERT ({current_month_str} — {selected_scope})**: "
        f"**{cur_pct:.2f}%** (${cur_pnl:,.2f}) breaches your **{bad_month_pct:.1f}%** limit."
    )
elif cur_pct <= bad_month_pct * 0.7:
    st.warning(
        f"⚠️ **Approaching Limit ({current_month_str} — {selected_scope})**: "
        f"**{cur_pct:.2f}%** (${cur_pnl:,.2f}) — close to **{bad_month_pct:.1f}%**."
    )
else:
    st.success(f"✅ **{current_month_str} ({selected_scope})**: {cur_pct:.2f}% (${cur_pnl:,.2f}) — within risk limits.")

# --- Top KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Net P&L", f"${scoped_df['profit'].sum():,.2f}")
c2.metric("This Month", f"{cur_pct:.2f}%", f"${cur_pnl:,.2f}")
c3.metric("Win Rate", f"{scoped_df['is_win'].mean() * 100:.1f}%", f"{len(scoped_df)} trades")
c4.metric("Bad Months (≤ -7%)", str(int((monthly["return_pct"] <= bad_month_pct).sum())))

# --- BEST PAIRS FOR THIS / SELECTED MONTH ---
st.subheader("🏆 Which Pair Is Better for You in a Given Month?")
pick_month = st.selectbox(
    "Choose calendar month to rank your pairs",
    options=list(range(1, 13)),
    index=pd.Timestamp.utcnow().month - 1,
    format_func=lambda m: calendar.month_name[m],
)

month_trades = df[df["month_num"] == pick_month]
if month_trades.empty:
    st.info(f"No historical trades recorded in **{calendar.month_name[pick_month]}** yet.")
else:
    pair_month = (
        month_trades.groupby("clean_symbol", as_index=False)
        .agg(
            trades=("ticket", "count"),
            years_seen=("year", "nunique"),
            net_pnl=("profit", "sum"),
            wins=("is_win", "sum"),
        )
    )
    pair_month["win_rate_%"] = (pair_month["wins"] / pair_month["trades"] * 100).round(1)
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
    st.dataframe(pair_month, width="stretch", hide_index=True)

# --- Seasonal (Cross-Year) Forecast for Next 12 Months ---
monthly_year = (
    scoped_df.groupby(["year", "month_num"], as_index=False)
    .agg(net_pnl=("profit", "sum"), trades=("ticket", "count"))
)
monthly_year["return_pct"] = (monthly_year["net_pnl"] / starting_balance) * 100.0
monthly_year["is_bad"] = monthly_year["return_pct"] <= bad_month_pct

seasonality = (
    monthly_year.groupby("month_num", as_index=False)
    .agg(
        years_seen=("year", "nunique"),
        bad_years=("is_bad", "sum"),
        avg_return_pct=("return_pct", "mean"),
    )
)
seasonality["bad_rate_pct"] = (seasonality["bad_years"] / seasonality["years_seen"]) * 100.0

start_period = pd.Timestamp.utcnow().to_period("M")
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
st.dataframe(pd.DataFrame(forecast_rows), width="stretch", hide_index=True)

# --- Monthly Chart & Table ---
st.subheader("📅 Monthly Return % History")
st.bar_chart(monthly.set_index("month")["return_pct"])
st.dataframe(monthly.sort_values("month", ascending=False), width="stretch", hide_index=True)

# --- Raw Trade Journal ---
st.subheader("🧾 Trade Journal (Normalized Symbols)")
cols = [c for c in ["ticket", "raw_symbol", "clean_symbol", "order_type", "lots", "open_price", "close_price", "profit", "month"] if c in scoped_df.columns]
st.dataframe(scoped_df[cols], width="stretch", hide_index=True)
