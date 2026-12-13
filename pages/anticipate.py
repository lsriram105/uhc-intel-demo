import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dash_table, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.theme import BLUE, INK, MUTED, STATUS, status_choropleth
from uhcdemo.ui import TABLE_STYLE, card, fmt, graph, kpi, model_card, page_header

dash.register_page(__name__, path="/anticipate", name="Anticipate", order=3)


def layout():
    R = results()
    st = R.dengue_status.sort_values("ratio_to_threshold", ascending=False)
    fc = R.forecast
    bt = R.dengue_model.backtest
    gain = np.mean([1 - v["mae_model"] / v["mae_naive"] for v in bt.values()]) * 100
    cov = np.mean([v["coverage80"] for v in bt.values()]) * 100
    last_w = R.dengue.week_start.max()
    options = [{"label": f"{r.lgu}  ·  {r.status}", "value": r.psgc} for r in st.itertuples()]
    epi = st[st.status == "Epidemic"]
    default = (epi if len(epi) else st).sort_values("last4_cases", ascending=False).iloc[0].psgc
    return html.Div([
        page_header("3 · Anticipate", "Dengue early warning, four weeks ahead",
                    "Each LGU's cases are compared with its own endemic channel (what is normal for that week), and "
                    "a forecasting model projects the next four weeks with a range. Alerts go to people early enough "
                    "to act: clean-up drives, larviciding and surge staffing.", "trend"),
        html.Div([
            kpi("Epidemic", str(int((st.status == "Epidemic").sum())), "LGUs above epidemic threshold", tone="alert"),
            kpi("Alert", str(int((st.status == "Alert").sum())), "LGUs above usual (75th pct)"),
            kpi("Cases, last 4 weeks", fmt(st.last4_cases.sum()), f"to week of {last_w:%d %b %Y}"),
            kpi("Forecast, next 4 weeks", fmt(fc.p50.sum()), f"80% range {fmt(fc.p10.sum())} to {fmt(fc.p90.sum())}"),
        ], className="grid g-kpi"),
        html.Div([
            card([graph("den-map", height=470)], title="Early-warning status by LGU",
                 subtitle="Worst of: last 4 weeks observed, or next 4 weeks forecast · click to drill down"),
            card([dash_table.DataTable(
                id="den-table", page_size=10, sort_action="native",
                data=st.assign(ratio=st.ratio_to_threshold.map(lambda v: f"{v:.1f}×"),
                               fc=st.fc4_p50.round(0).astype(int))[["lgu", "status", "last4_cases", "fc", "ratio"]].to_dict("records"),
                columns=[{"name": "LGU", "id": "lgu"}, {"name": "Status", "id": "status"},
                         {"name": "Last 4 wk", "id": "last4_cases"}, {"name": "Next 4 wk", "id": "fc"},
                         {"name": "vs threshold", "id": "ratio"}],
                style_data_conditional=TABLE_STYLE["style_data_conditional"] + [
                    {"if": {"filter_query": '{status} = "Epidemic"', "column_id": "status"}, "color": "#B4331F", "fontWeight": 700},
                    {"if": {"filter_query": '{status} = "Alert"', "column_id": "status"}, "color": "#8A6100", "fontWeight": 700}],
                **{k: v for k, v in TABLE_STYLE.items() if k != "style_data_conditional"})],
                title="Ranked watch list", subtitle="Highest ratio to epidemic threshold first"),
        ], className="grid g-21"),
        card([
            html.Div([html.Div([html.Label("LGU", className="control-label"),
                                dcc.Dropdown(id="den-lgu", options=options, value=default, clearable=False)],
                               className="control", style={"maxWidth": "420px"})], className="controls"),
            graph("den-channel", height=440),
        ], title="Endemic channel and forecast", subtitle="2026 weekly cases against what is normal for each week"),
        html.Div([
            card(graph("den-backtest", height=260), title="How good is the forecast?",
                 subtitle="Backtest: trained to June 2025, tested on the next 12 months"),
            model_card("Dengue forecast model", [
                ("Algorithm", "Gradient boosting (Poisson), one model per horizon (1-4 weeks); negative-binomial 80% range"),
                ("Inputs", "Recent cases, 4-12 week trends, rainfall 2-9 weeks earlier, season, density"),
                ("Accuracy", f"{gain:.0f}% lower error than 'same as this week'"),
                ("Range", f"{cov:.0f}% of actual weeks fell inside the 80% range"),
            ], "Thresholds use 2020-2025 (2019 epidemic excluded). Small LGUs need at least 4 cases to trigger an "
               "alert, to avoid noise. A forecast prompts investigation; it does not replace case verification."),
        ], className="grid g-2"),
    ])


@callback(Output("den-map", "figure"), Input("den-lgu", "value"))
def _map(_):
    st = results().dengue_status
    cd = np.stack([st.lgu, st.status, st.status_now, st.status_next, st.last4_cases, st.fc4_p50.round(0), st.ratio_to_threshold], axis=1)
    return status_choropleth(ds.geojson(), st, "status",
                             "<b>%{customdata[0]}</b> · %{customdata[1]}<br>Now: %{customdata[2]} (%{customdata[4]} cases, 4 wk)"
                             "<br>Next 4 wk: %{customdata[3]} (≈%{customdata[5]} forecast)<br>%{customdata[6]:.1f}× epidemic threshold<extra></extra>",
                             cd, height=470)


@callback(Output("den-lgu", "value"), Input("den-map", "clickData"), prevent_initial_call=True)
def _click(click):
    return click["points"][0]["location"]


@callback(Output("den-channel", "figure"), Input("den-lgu", "value"))
def _channel(psgc):
    R = results()
    d = R.dengue[(R.dengue.lgu_psgc == psgc) & (R.dengue.week_start >= "2026-01-01")]
    ch = R.channel[R.channel.lgu_psgc == psgc].set_index("iso_week")
    fc = R.forecast[R.forecast.lgu_psgc == psgc]
    weeks = pd.concat([d[["week_start", "iso_week"]], fc[["week_start", "iso_week"]]])
    c = ch.reindex(weeks.iso_week.clip(upper=52))
    x = weeks.week_start
    ymax = max(c.epidemic.max() * 1.25, d.cases.max() * 1.12, fc.p90.max() * 1.08, 5)
    fig = go.Figure()
    zones = [("Expected", np.zeros(len(c)), c["median"], "rgba(46,158,91,.10)"),
             ("Usual range", c["median"], c.q75, "rgba(46,158,91,.20)"),
             ("Alert zone", c.q75, c.epidemic, "rgba(242,169,0,.20)"),
             ("Epidemic zone", c.epidemic, np.full(len(c), ymax), "rgba(214,69,69,.06)")]
    for name, lo, hi, col in zones:
        fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=col,
                                 name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=c.epidemic, mode="lines", line=dict(color=STATUS["Epidemic"], width=1.2, dash="dot"),
                             name="Epidemic threshold", hovertemplate="Threshold %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d.week_start, y=d.cases, mode="lines+markers", name="Observed cases",
                             line=dict(color=INK, width=2), marker=dict(size=5),
                             hovertemplate="Week of %{x|%d %b}: %{y} cases<extra></extra>"))
    fx = pd.concat([d.week_start.tail(1), fc.week_start])
    p10 = np.r_[d.cases.tail(1), fc.p10]; p90 = np.r_[d.cases.tail(1), fc.p90]; p50 = np.r_[d.cases.tail(1), fc.p50]
    fig.add_trace(go.Scatter(x=fx, y=p10, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx, y=p90, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(62,111,216,.22)",
                             name="Forecast 80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx, y=p50, mode="lines+markers", name="Forecast", line=dict(color=BLUE, width=2.4, dash="dash"),
                             marker=dict(size=6), customdata=np.stack([p10, p90], axis=1),
                             hovertemplate="Week of %{x|%d %b}: ≈%{y:.0f} (%{customdata[0]:.0f} to %{customdata[1]:.0f})<extra>Forecast</extra>"))
    fig.add_vline(x=d.week_start.max(), line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_annotation(x=d.week_start.max(), y=ymax * 0.97, text="Today", showarrow=False, xanchor="right",
                       font=dict(color=MUTED, size=11), xshift=-4)
    fig.update_layout(height=440, yaxis=dict(title="Cases per week", range=[0, ymax]), hovermode="x unified",
                      legend=dict(y=1.06), margin=dict(l=4, r=10, t=40, b=4))
    return fig


@callback(Output("den-backtest", "figure"), Input("den-lgu", "value"))
def _bt(_):
    bt = results().dengue_model.backtest
    h = [f"{k} week{'s' if k > 1 else ''} ahead" for k in bt]
    fig = go.Figure([
        go.Bar(name="Same as this week (baseline)", x=h, y=[v["mae_naive"] for v in bt.values()], marker_color="#B8C4D0",
               marker_cornerradius=4, hovertemplate="%{x}: %{y:.2f} cases<extra>Baseline</extra>"),
        go.Bar(name="AI forecast", x=h, y=[v["mae_model"] for v in bt.values()], marker_color=BLUE, marker_cornerradius=4,
               hovertemplate="%{x}: %{y:.2f} cases<extra>AI forecast</extra>"),
    ])
    fig.update_layout(height=260, barmode="group", yaxis=dict(title="Avg error (cases / LGU / week)"),
                      legend=dict(y=1.08), margin=dict(l=4, r=4, t=30, b=4), bargroupgap=0.08)
    return fig
