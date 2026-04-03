"""
dashboard.py
------------
NVDA Earnings Analysis Dashboard — Case Study

Run with:  streamlit run dashboard.py

Required packages:
    streamlit, plotly, pandas, numpy, scipy
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

from data_loader import (
    FACTORS,
    compute_decomposition,
    compute_factor_contributions,
    get_event_study,
    load_earnings,
    load_loadings,
    load_returns,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NVDA Earnings Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

COLORS = {
    "total": "#1f77b4",
    "factor": "#ff7f0e",
    "idio": "#2ca02c",
    "market": "#d62728",
}

RET_LABELS = {
    "total_return": "Total Return",
    "factor_return": "Factor Return",
    "idio_return": "Idiosyncratic Return",
}


# ── Data ───────────────────────────────────────────────────────────────────────
@st.cache_data  # Streamlit reruns the entire script on each widget interaction; cache prevents redundant I/O
def load_all():
    returns = load_returns()
    loadings = load_loadings()
    earnings = load_earnings()
    decomp = compute_decomposition(returns, loadings)
    factor_contribs = compute_factor_contributions(returns, loadings)
    return returns, loadings, earnings, decomp, factor_contribs


returns, loadings, earnings, decomp, factor_contribs = load_all()


# ── Helpers ────────────────────────────────────────────────────────────────────
def add_earnings_vlines(fig, earnings, row=None, col=None):
    for d in earnings:
        kwargs = dict(
            line_color="purple", line_width=1, line_dash="dot", opacity=0.5,
        )
        if row is not None:
            fig.add_vline(x=str(d.date()), row=row, col=col, **kwargs)
        else:
            fig.add_vline(x=str(d.date()), **kwargs)
    return fig


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("NVIDIA (NVDA) Earnings Analysis Dashboard")
st.caption(
    "Data: 9/30/2022 – 9/30/2025  |  "
    "Earnings released after market close at 4:20 PM ET  |  "
    "Day 0 = first trading day after announcement"
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Overview",
        "Event Study",
        "Return Decomposition",
        "Volatility Analysis",
        "Statistical Reliability",
    ]
)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # Key metrics
    total_ret = (1 + decomp["total_return"]).prod() - 1
    ann_vol = decomp["total_return"].std() * np.sqrt(252)
    sharpe = decomp["total_return"].mean() / (decomp["total_return"].std()) * np.sqrt(252)
    cum_series = (1 + decomp["total_return"]).cumprod()
    max_dd = (cum_series / cum_series.cummax() - 1).min()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("3-Year Total Return", f"{total_ret:.1%}")
    c2.metric("Annualised Volatility", f"{ann_vol:.1%}")
    c3.metric("Sharpe Ratio (ann.)", f"{sharpe:.2f}")
    c4.metric("Max Drawdown", f"{max_dd:.1%}")

    st.divider()

    # Cumulative returns
    cum_total = (1 + decomp["total_return"]).cumprod()
    cum_factor = (1 + decomp["factor_return"]).cumprod()
    cum_idio = (1 + decomp["idio_return"]).cumprod()
    cum_market = (1 + returns["Market"]).cumprod()

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=cum_total.index, y=cum_total,
        name="NVDA Total", line=dict(color=COLORS["total"], width=2.5),
    ))
    fig1.add_trace(go.Scatter(
        x=cum_factor.index, y=cum_factor,
        name="Factor Component", line=dict(color=COLORS["factor"], width=1.5, dash="dash"),
    ))
    fig1.add_trace(go.Scatter(
        x=cum_idio.index, y=cum_idio,
        name="Idiosyncratic Component", line=dict(color=COLORS["idio"], width=1.5, dash="dot"),
    ))
    fig1.add_trace(go.Scatter(
        x=cum_market.index, y=cum_market,
        name="Market Factor", line=dict(color=COLORS["market"], width=1.5, dash="dashdot"),
    ))
    add_earnings_vlines(fig1, earnings)

    fig1.update_layout(
        title="Cumulative Returns: NVDA vs. Factor & Idiosyncratic Components (purple dots = earnings dates)",
        xaxis_title="Date", yaxis_title="Growth of $1",
        hovermode="x unified", height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Earnings reaction-day table
    st.subheader("Earnings Reaction Day Returns")
    st.caption("Day 0: first trading day after each earnings announcement")

    event_df0 = get_event_study(decomp, earnings, window=0)
    reaction_tbl = event_df0[event_df0["relative_day"] == 0].copy()
    reaction_tbl["Earnings Date"] = reaction_tbl["earnings_date"].dt.strftime("%Y-%m-%d")
    reaction_tbl["Reaction Date"] = reaction_tbl["date"].dt.strftime("%Y-%m-%d")

    display_tbl = reaction_tbl[
        ["Earnings Date", "Reaction Date", "total_return", "factor_return", "idio_return"]
    ].rename(columns={
        "total_return": "Total Return",
        "factor_return": "Factor Return",
        "idio_return": "Idio. Return",
    })

    st.dataframe(
        display_tbl.style
        .format({"Total Return": "{:.2%}", "Factor Return": "{:.2%}", "Idio. Return": "{:.2%}"})
        .map(lambda v: "color: green" if v > 0 else "color: red",
             subset=["Total Return", "Factor Return", "Idio. Return"]),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EVENT STUDY
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Event Study: NVDA Returns Around Earnings Announcements")

    col_ctrl, _ = st.columns([1, 3])
    with col_ctrl:
        window = st.slider("Event window (trading days)", 5, 15, 10, key="es_window")
        ret_choice = st.selectbox(
            "Return type", list(RET_LABELS.values()), key="es_ret",
        )
    ret_col = {v: k for k, v in RET_LABELS.items()}[ret_choice]

    event_df = get_event_study(decomp, earnings, window=window)

    avg = event_df.groupby("relative_day")[list(RET_LABELS.keys())].mean()
    sem = event_df.groupby("relative_day")[list(RET_LABELS.keys())].sem()

    # Average return per relative day
    fig2a = go.Figure()
    fig2a.add_trace(go.Bar(
        x=avg.index,
        y=avg[ret_col],
        error_y=dict(type="data", array=1.96 * sem[ret_col], visible=True),  # ±1.96 SE ≈ 95% CI
        marker_color=["#2ca02c" if v > 0 else "#d62728" for v in avg[ret_col]],
    ))
    fig2a.add_vline(x=0, line_color="black", line_width=2,
                    annotation_text="Day 0", annotation_position="top right")
    fig2a.update_layout(
        title=f"Average {ret_choice} by Event-Time Day (±1.96 SE, n=12 events)",
        xaxis_title="Days Relative to Earnings",
        yaxis_title="Average Daily Return",
        yaxis_tickformat=".2%",
        height=380,
    )
    st.plotly_chart(fig2a, use_container_width=True)

    # Cumulative average return in event time
    fig2b = go.Figure()
    for col, color in zip(RET_LABELS.keys(), COLORS.values()):
        cum_avg = avg[col].cumsum()
        fig2b.add_trace(go.Scatter(
            x=cum_avg.index, y=cum_avg,
            name=RET_LABELS[col], line=dict(color=color, width=2),
        ))
    fig2b.add_vline(x=0, line_color="black", line_width=2)
    fig2b.update_layout(
        title="Cumulative Average Return in Event Time (averaged across all 12 events)",
        xaxis_title="Days Relative to Earnings",
        yaxis_title="Cumulative Return",
        yaxis_tickformat=".2%",
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(fig2b, use_container_width=True)

    # Pre / During / Post summary
    st.divider()
    st.subheader("Pre / During / Post Period Summary")

    col_pre, col_post = st.columns(2)
    with col_pre:
        pre_win = st.slider("Pre-earnings days (before Day 0)", 1, window, min(5, window))
    with col_post:
        post_win = st.slider("Post-earnings days (after Day 0)", 1, window, min(5, window))

    period_records = []
    for earn_date in earnings:
        ev = event_df[event_df["earnings_date"] == earn_date]
        for period_label, mask in [
            (f"Pre (Day -{pre_win} to -1)", (ev["relative_day"] >= -pre_win) & (ev["relative_day"] < 0)),
            ("During (Day 0)",               ev["relative_day"] == 0),
            (f"Post (Day +1 to +{post_win})", (ev["relative_day"] > 0) & (ev["relative_day"] <= post_win)),
        ]:
            totals = ev.loc[mask, list(RET_LABELS.keys())].sum()
            period_records.append({"period": period_label, "earnings_date": earn_date, **totals.to_dict()})

    period_df = pd.DataFrame(period_records)
    period_avg = period_df.groupby("period")[list(RET_LABELS.keys())].mean()
    period_order = [f"Pre (Day -{pre_win} to -1)", "During (Day 0)", f"Post (Day +1 to +{post_win})"]
    period_avg = period_avg.reindex(period_order)

    fig2c = go.Figure()
    for col, color in zip(RET_LABELS.keys(), COLORS.values()):
        fig2c.add_trace(go.Bar(
            name=RET_LABELS[col], x=period_avg.index, y=period_avg[col], marker_color=color,
        ))
    fig2c.update_layout(
        barmode="group",
        title="Average Cumulative Return by Period across All Earnings Events",
        yaxis_tickformat=".2%",
        height=380,
    )
    st.plotly_chart(fig2c, use_container_width=True)

    # Per-event heatmap
    st.subheader("Per-Event Return Heatmap")
    pivot = event_df.pivot(index="event_num", columns="relative_day", values=ret_col)
    pivot.index = [e.strftime("%Y-%m-%d") for e in earnings[: len(pivot)]]

    fig2d = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        labels={"x": "Relative Day", "y": "Earnings Date", "color": "Return"},
        title=f"Heatmap: {ret_choice} per Earnings Event",
        aspect="auto",
        text_auto=".1%",
    )
    fig2d.update_layout(height=420)
    st.plotly_chart(fig2d, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RETURN DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Return Decomposition: Total = Factor-Based + Idiosyncratic")

    roll_win = st.slider("Rolling window (trading days)", 21, 63, 21, key="rd_roll")

    roll_var = {
        col: decomp[col].rolling(roll_win).var() * 252
        for col in ["total_return", "factor_return", "idio_return"]
    }
    idio_share = roll_var["idio_return"] / roll_var["total_return"]

    fig3a = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=[
            f"Rolling {roll_win}-Day Annualised Variance",
            "Idiosyncratic Share of Total Variance",
        ],
    )
    for col, label, color in zip(
        ["total_return", "factor_return", "idio_return"],
        ["Total", "Factor", "Idiosyncratic"],
        [COLORS["total"], COLORS["factor"], COLORS["idio"]],
    ):
        fig3a.add_trace(
            go.Scatter(x=decomp.index, y=roll_var[col], name=label, line=dict(color=color)),
            row=1, col=1,
        )
    fig3a.add_trace(
        go.Scatter(
            x=decomp.index, y=idio_share, name="Idio. Share",
            line=dict(color="purple"), fill="tozeroy", showlegend=False,
        ),
        row=2, col=1,
    )
    add_earnings_vlines(fig3a, earnings, row=1, col=1)
    add_earnings_vlines(fig3a, earnings, row=2, col=1)

    fig3a.update_yaxes(tickformat=".0%", row=2, col=1)
    fig3a.update_layout(height=520, hovermode="x unified")
    st.plotly_chart(fig3a, use_container_width=True)

    # Decomposition on earnings reaction days
    st.subheader("Factor vs. Idiosyncratic Decomposition on Each Earnings Reaction Day")

    rx = get_event_study(decomp, earnings, window=0)
    rx = rx[rx["relative_day"] == 0].copy()
    rx["label"] = rx["earnings_date"].dt.strftime("%Y-%m-%d")

    fig3b = go.Figure()
    fig3b.add_trace(go.Bar(x=rx["label"], y=rx["factor_return"], name="Factor",
                           marker_color=COLORS["factor"]))
    fig3b.add_trace(go.Bar(x=rx["label"], y=rx["idio_return"], name="Idiosyncratic",
                           marker_color=COLORS["idio"]))
    fig3b.add_trace(go.Scatter(
        x=rx["label"], y=rx["total_return"], name="Total",
        mode="markers+lines",
        marker=dict(size=9, color=COLORS["total"], symbol="diamond"),
        line=dict(color=COLORS["total"]),
    ))
    fig3b.update_layout(
        barmode="relative",
        title="Earnings Reaction Day: Stacked Factor vs. Idiosyncratic Return (total = diamond)",
        yaxis_tickformat=".1%",
        height=400,
    )
    st.plotly_chart(fig3b, use_container_width=True)

    # ── Per-factor breakdown on earnings reaction days ─────────────────────────
    st.subheader("Per-Factor Return Contributions on Each Earnings Reaction Day")
    st.caption("Each bar segment = loading[t-1] × factor_return[t] for that factor. Ranked by full-period variance contribution.")

    # Rank factors by full-period variance contribution and let user pick top N
    fc_var_ranked = (factor_contribs[FACTORS].var() * 252).sort_values(ascending=False)
    top_n = st.slider("Number of top factors to show", 3, len(FACTORS), 6, key="top_n_factors")
    top_factors = fc_var_ranked.index[:top_n].tolist()

    # Isolate only Day 0 dates, then pull the per-factor contribution rows
    rx_dates = rx["date"].values
    rx_fc = factor_contribs.loc[factor_contribs.index.isin(rx_dates), top_factors].copy()
    rx_fc.index = rx["label"].values  # label as earnings date string

    fig3c = go.Figure()
    for f in top_factors:
        fig3c.add_trace(go.Bar(name=f, x=rx_fc.index, y=rx_fc[f]))
    # Overlay total return as a diamond marker for reference
    fig3c.add_trace(go.Scatter(
        x=rx["label"], y=rx["total_return"], name="Total Return",
        mode="markers", marker=dict(size=9, color=COLORS["total"], symbol="diamond"),
    ))
    fig3c.update_layout(
        barmode="relative",
        title="Earnings Reaction Day: Per-Factor Contributions (stacked, total = diamond)",
        yaxis_tickformat=".1%",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig3c, use_container_width=True)

    # ── Cumulative per-factor contributions over full period ───────────────────
    st.subheader("Cumulative Per-Factor Return Contributions (Full Period)")

    cum_fc = factor_contribs[top_factors].cumsum()
    fig3d = go.Figure()
    for f in top_factors:
        fig3d.add_trace(go.Scatter(
            x=cum_fc.index, y=cum_fc[f], name=f, mode="lines",
        ))
    add_earnings_vlines(fig3d, earnings)
    fig3d.update_layout(
        title="Cumulative Factor Contributions to NVDA Return (purple dots = earnings dates)",
        xaxis_title="Date",
        yaxis_title="Cumulative Contribution",
        yaxis_tickformat=".0%",
        hovermode="x unified",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig3d, use_container_width=True)

    # ── Factor variance contributions (full period) ────────────────────────────
    st.subheader("Individual Factor Variance Contributions (Full Period)")

    fc_var_series = factor_contribs[FACTORS].var() * 252
    fc_var_series = fc_var_series.sort_values(ascending=False)

    col_bar, col_pie = st.columns(2)
    with col_bar:
        fig3e = px.bar(
            x=fc_var_series.index, y=fc_var_series.values,
            labels={"x": "Factor", "y": "Annualised Variance"},
            title="Factor Variance Contributions (annualised)",
            color_discrete_sequence=[COLORS["factor"]],
        )
        fig3e.update_layout(height=320)
        st.plotly_chart(fig3e, use_container_width=True)

    with col_pie:
        tv = decomp["total_return"].var()
        fv = decomp["factor_return"].var()
        iv = tv - fv  # residual share so factor + idio = 100% of total variance
        fig3f = go.Figure(go.Pie(
            labels=["Factor", "Idiosyncratic"],
            values=[fv, iv],
            marker_colors=[COLORS["factor"], COLORS["idio"]],
            hole=0.35,
        ))
        fig3f.update_layout(
            title="Variance Attribution (% of total return variance)",
            height=320,
        )
        st.plotly_chart(fig3f, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — VOLATILITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Volatility Analysis Around Earnings Events")

    vol_roll = st.slider("Rolling vol window (trading days)", 10, 42, 21, key="vol_roll")

    roll_vol_total = decomp["total_return"].rolling(vol_roll).std() * np.sqrt(252)
    roll_vol_idio  = decomp["idio_return"].rolling(vol_roll).std() * np.sqrt(252)

    fig4a = go.Figure()
    fig4a.add_trace(go.Scatter(x=decomp.index, y=roll_vol_total, name="Total Vol",
                               line=dict(color=COLORS["total"], width=2)))
    fig4a.add_trace(go.Scatter(x=decomp.index, y=roll_vol_idio, name="Idio. Vol",
                               line=dict(color=COLORS["idio"], width=2, dash="dot")))
    add_earnings_vlines(fig4a, earnings)

    fig4a.update_layout(
        title=f"Rolling {vol_roll}-Day Annualised Volatility (purple = earnings dates)",
        yaxis_tickformat=".0%",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig4a, use_container_width=True)

    # Pre vs. Post vol per event
    st.subheader("Realised Volatility: Pre vs. Post Each Earnings Announcement")

    pre_post_days = st.slider("Days on each side for vol comparison", 5, 21, 10, key="vol_pp")

    trading_days = decomp.index.tolist()
    vol_rows = []
    for earn_date in earnings:
        future = [d for d in trading_days if d > earn_date]
        if not future:
            continue
        day0_pos = trading_days.index(future[0])
        pre_rets  = decomp["total_return"].iloc[max(0, day0_pos - pre_post_days): day0_pos]
        post_rets = decomp["total_return"].iloc[day0_pos + 1: day0_pos + 1 + pre_post_days]
        pre_idio  = decomp["idio_return"].iloc[max(0, day0_pos - pre_post_days): day0_pos]
        post_idio = decomp["idio_return"].iloc[day0_pos + 1: day0_pos + 1 + pre_post_days]
        vol_rows.append({
            "Earnings Date": earn_date.strftime("%Y-%m-%d"),
            "Pre Total Vol":  pre_rets.std()  * np.sqrt(252),
            "Post Total Vol": post_rets.std() * np.sqrt(252),
            "Pre Idio Vol":   pre_idio.std()  * np.sqrt(252),
            "Post Idio Vol":  post_idio.std() * np.sqrt(252),
        })
    vol_df = pd.DataFrame(vol_rows)

    fig4b = go.Figure()
    for col, color, name in [
        ("Pre Total Vol",  "#5b9bd5", "Pre Total"),
        ("Post Total Vol", "#e05c5c", "Post Total"),
        ("Pre Idio Vol",   "#70ad47", "Pre Idio"),
        ("Post Idio Vol",  "#ed7d31", "Post Idio"),
    ]:
        fig4b.add_trace(go.Bar(x=vol_df["Earnings Date"], y=vol_df[col],
                               name=name, marker_color=color))
    fig4b.update_layout(
        barmode="group",
        title=f"Realised Vol: {pre_post_days} Days Pre vs. Post Earnings (annualised)",
        yaxis_tickformat=".0%",
        height=400,
    )
    st.plotly_chart(fig4b, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Pre Total Vol (anualised)",  f"{vol_df['Pre Total Vol'].mean():.1%}")
    c2.metric("Avg Post Total Vol (anualised)", f"{vol_df['Post Total Vol'].mean():.1%}",
              delta=f"{vol_df['Post Total Vol'].mean() - vol_df['Pre Total Vol'].mean():.1%}")
    c3.metric("Avg Pre Idio Vol (anualised)",   f"{vol_df['Pre Idio Vol'].mean():.1%}")
    c4.metric("Avg Post Idio Vol (anualised)",  f"{vol_df['Post Idio Vol'].mean():.1%}",
              delta=f"{vol_df['Post Idio Vol'].mean() - vol_df['Pre Idio Vol'].mean():.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — STATISTICAL RELIABILITY
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Statistical Reliability of Earnings-Day Findings")

    event_full = get_event_study(decomp, earnings, window=10)
    reaction   = event_full[event_full["relative_day"] == 0]
    reaction_dates = set(reaction["date"].values)
    non_earnings   = decomp[~decomp.index.isin(reaction_dates)]  # control group for t-tests

    # Hypothesis tests
    st.markdown("### Hypothesis Tests")

    for col, label in RET_LABELS.items():
        er_vals  = reaction[col].values
        non_vals = non_earnings[col].values

        t0, p0 = stats.ttest_1samp(er_vals, 0)
        t2, p2 = stats.ttest_ind(er_vals, non_vals)
        mean_er = er_vals.mean()
        ci = stats.t.interval(0.95, len(er_vals) - 1, loc=mean_er, scale=stats.sem(er_vals))

        with st.expander(f"**{label}** — Earnings Reaction Day Statistics", expanded=(col == "total_return")):
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Mean Return (Day 0)", f"{mean_er:.2%}")
            cc2.metric("95% CI", f"[{ci[0]:.2%}, {ci[1]:.2%}]")
            cc3.metric("t-stat vs. zero",          f"{t0:.2f}", delta=f"p = {p0:.3f}")
            cc4.metric("t-stat vs. non-earnings",  f"{t2:.2f}", delta=f"p = {p2:.3f}")

            if p0 < 0.05:
                st.success(f"Significant at 5% vs. zero (p = {p0:.3f})")
            elif p0 < 0.10:
                st.warning(f"Marginally significant at 10% vs. zero (p = {p0:.3f}), n = {len(er_vals)}")
            else:
                st.error(
                    f"Not significant at 10% vs. zero (p = {p0:.3f}). "
                    f"With only n = {len(er_vals)} events, low power to detect all but very large effects."
                )

    st.divider()
    st.markdown("### Caveats & Limitations")

    st.markdown(
        """
        | Limitation | Detail |
        |---|---|
        | **Small sample** | Only 12 earnings events over 3 years — statistical power is low. Tests fail to reject H₀ even for economically meaningful effects unless magnitude is very large. |
        | **Regime Shift** | NVDA's factor exposures, market beta, and volatility changed substantially (e.g. the AI/GPU boom from late 2022). Pre/post comparisons span structurally different regimes. |
        | **Factor model precision** | Idiosyncratic returns depend on loading quality. Lagged exposures introduce estimation error; the model may misattribute alpha as factor return or vice versa. |
        | **Multiple testing** | Testing across multiple windows, return types, and periods inflates the probability of spurious findings — at least one result may appear significant purely by chance. |
        | **Event contamination** | Some pre-earnings moves may reflect guidance leaks or macro events, making a clean causal attribution difficult. |
        | **After-hours timing** | All earnings are released after close; the next-day return (Day 0) captures the initial reaction but not the full price discovery across subsequent days. |
        """
    )
