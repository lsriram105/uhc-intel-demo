import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.theme import BLUE, GRID, MUTED, ORANGE, SERIES, TEAL, choropleth
from uhcdemo.ui import card, fmt, graph, kpi, model_card, page_header

dash.register_page(__name__, path="/assess", name="Assess", order=2)


def layout():
    R = results()
    tb, m = R.tb, R.tb_model
    exp, lo, hi, notif = tb.expected_cases.sum(), tb.expected_lo.sum(), tb.expected_hi.sum(), tb.notified_cases.sum()
    imp = m.importance
    impfig = go.Figure(go.Bar(x=imp.importance, y=imp.feature, orientation="h", marker_color=TEAL, marker_cornerradius=4,
                              text=[f"{v:.0%}" for v in imp.importance], textposition="outside",
                              hovertemplate="%{y}: %{x:.0%} of model skill<extra></extra>"))
    impfig.update_layout(height=280, xaxis=dict(visible=False, range=[0, imp.importance.max() * 1.25]), margin=dict(l=4, r=10, t=4, b=4))
    better = (1 - m.cv_mae / m.cv_baseline_mae) * 100
    return html.Div([
        page_header("2 · Assess", "How big is the TB need, and how much are we missing?",
                    "A model learns TB yield from 780 portable chest X-ray + AI screening events, then estimates "
                    "expected incidence in every LGU. Expected minus notified gives the cases we are likely missing, "
                    "with an 80% range, so it is read as an estimate and not a count.", "activity"),
        html.Div([
            kpi("Expected cases, 2025", fmt(exp), f"80% range {fmt(lo)} to {fmt(hi)}", "lungs"),
            kpi("Notified, 2025", fmt(notif), "From routine notification (synthetic)"),
            kpi("Estimated missed", fmt(tb.missing_cases.sum()), "Expected minus notified, by LGU", tone="alert"),
            kpi("Case detection", f"{notif / exp * 100:.0f}%", "Notified as share of expected", tone="default"),
        ], className="grid g-kpi"),
        html.Div([
            card([graph("tb-map", height=470)], title="Estimated missed TB cases per 100,000",
                 subtitle="Click an LGU to see its numbers"),
            card([html.Div(id="tb-lgu")], title="LGU detail", subtitle="Estimate, range and what drives it"),
        ], className="grid g-21"),
        html.Div([
            card([graph("tb-dumbbell", height=470)], title="Expected vs notified, top 15 LGUs by missed cases",
                 subtitle="Bar = model's 80% range · ◆ expected · ● notified"),
            html.Div([
                card([
                    html.Div([html.Span("Target case-detection rate: ", className="muted"), html.B(id="tb-target-val")],
                             className="slider-head"),
                    dcc.Slider(id="tb-target", min=70, max=95, step=1, value=90, marks={70: "70%", 80: "80%", 90: "90%", 95: "95%"}),
                    html.Div(id="tb-whatif", className="insight mt"),
                ], title="What if detection improved?", subtitle="Additional people found and treated"),
                card(graph(figure=impfig, height=280), title="What drives the estimate",
                     subtitle="Permutation importance (share of model skill)"),
            ]),
        ], className="grid g-21"),
        model_card("TB burden model", [
            ("Algorithm", "Gradient boosting (Poisson), plus 10th/90th percentile models for the range"),
            ("Training data", "780 active case-finding events (portable CXR + AI), weighted by people screened"),
            ("Validation", f"5-fold cross-validation: error {m.cv_mae:.0f} vs {m.cv_baseline_mae:.0f} per 100k for a flat average ({better:.0f}% better)"),
            ("Use", "Rank where to send case-finding teams. Not for individual diagnosis."),
        ], "Screening sites are not a random sample, so estimates for LGUs unlike any screened site are less certain. "
           "Validate with local programme data before acting, and re-train as new screening results arrive."),
    ])


@callback(Output("tb-map", "figure"), Output("tb-dumbbell", "figure"), Input("tb-target", "value"))
def _figs(_):
    tb = results().tb
    cd = np.stack([tb.lgu, tb.expected_cases, tb.expected_lo, tb.expected_hi, tb.notified_cases, tb.missing_cases,
                   tb.detection_pct], axis=1)
    mp = choropleth(ds.geojson(), tb, "missing_per_100k", hover=None, colorbar_title="per 100k", height=470)
    mp.update_traces(customdata=cd, hovertemplate="<b>%{customdata[0]}</b><br>Expected %{customdata[1]:,.0f} "
                     "(%{customdata[2]:,.0f} to %{customdata[3]:,.0f})<br>Notified %{customdata[4]:,}<br>"
                     "Missed ≈ %{customdata[5]:,.0f} · detection %{customdata[6]:.0f}%<extra></extra>")
    top = tb.sort_values("missing_cases", ascending=False).head(15).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=top.lgu, x=top.expected_hi - top.expected_lo, base=top.expected_lo, orientation="h",
                         marker_color="rgba(62,111,216,.18)", marker_line_width=0, name="80% range",
                         hovertemplate="%{y}: range %{base:,.0f} to %{x:,.0f}<extra></extra>", width=0.55))
    fig.add_trace(go.Scatter(y=top.lgu, x=top.expected_cases, mode="markers", name="Expected",
                             marker=dict(symbol="diamond", size=11, color=BLUE, line=dict(color="white", width=1.5)),
                             hovertemplate="%{y}: expected %{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(y=top.lgu, x=top.notified_cases, mode="markers", name="Notified",
                             marker=dict(size=10, color=ORANGE, line=dict(color="white", width=1.5)),
                             hovertemplate="%{y}: notified %{x:,}<extra></extra>"))
    fig.update_layout(height=470, xaxis=dict(title="TB cases (log scale)", type="log"), barmode="overlay",
                      legend=dict(y=1.02), margin=dict(l=4, r=10, t=30, b=4))
    return mp, fig


@callback(Output("tb-lgu", "children"), Input("tb-map", "clickData"))
def _lgu(click):
    tb = results().tb
    psgc = click["points"][0]["location"] if click else tb.sort_values("missing_per_100k", ascending=False).iloc[0].psgc
    r = tb[tb.psgc == psgc].iloc[0]
    L = results().lgus.set_index("psgc").loc[psgc]
    rows = [("Population", f"{r.population:,}"), ("Expected cases", f"{r.expected_cases:,.0f}"),
            ("80% range", f"{r.expected_lo:,.0f} to {r.expected_hi:,.0f}"), ("Notified", f"{r.notified_cases:,}"),
            ("Estimated missed", f"{r.missing_cases:,.0f}"), ("Case detection", f"{r.detection_pct:.0f}%"),
            ("Poverty incidence", f"{L.poverty_pct:.1f}%"), ("Travel to hospital", f"{L.travel_min_hospital:.0f} min")]
    return [html.Div(r.lgu, className="lgu-title"),
            html.Div(f"{r.province} · {'GIDA' if r.gida else 'Non-GIDA'}", className="lgu-sub"),
            *[html.Div([html.Span(k), html.Span(v)], className="stat-row") for k, v in rows],
            html.Div("Suggested action: prioritise portable CXR screening in high-poverty barangays and check "
                     "notification completeness with the RHU.", className="reason")]


@callback(Output("tb-whatif", "children"), Output("tb-target-val", "children"), Input("tb-target", "value"))
def _whatif(target):
    tb = results().tb
    extra = np.clip(tb.expected_cases * target / 100 - tb.notified_cases, 0, None)
    n = int(extra.sum())
    gida = int(extra[tb.gida].sum())
    return [html.Span("Reaching "), html.B(f"{target}%"), html.Span(" detection in every LGU would find about "),
            html.B(f"{n:,} more people"), html.Span(" with TB a year, "), html.B(f"{gida:,}"),
            html.Span(" of them in GIDAs. Each one found early also prevents onward transmission.")], f"{target}%"
