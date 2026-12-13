import dash
import numpy as np
import plotly.graph_objects as go
from dash import ALL, Input, Output, callback, dash_table, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.models import risk_index as ri
from uhcdemo.theme import SERIES, base_map, choropleth
from uhcdemo.ui import TABLE_STYLE, card, graph, kpi, page_header

dash.register_page(__name__, path="/prioritize", name="Prioritize", order=4)
COLORS = dict(zip(ri.INDICATORS, SERIES))


def _slider(k):
    name, desc = ri.INDICATORS[k]
    return html.Div([
        html.Div([html.Span([html.Span(className="swatch", style={"background": COLORS[k]}), name]),
                  html.B(id={"t": "wlabel", "k": k})], className="slider-head"),
        html.Div(desc, className="slider-desc"),
        dcc.Slider(id={"t": "w", "k": k}, min=0, max=50, step=5, value=ri.DEFAULT_WEIGHTS[k], marks=None,
                   tooltip={"placement": "bottom", "always_visible": False}),
    ], className="slider-row")


def layout():
    return html.Div([
        page_header("4 · Prioritize", "Where do we act first, and is it fair?",
                    "An explainable risk score combines the model outputs with access, poverty and data gaps. "
                    "You set the weights; every point of every score can be traced to one indicator. Then "
                    "allocate scarce teams: compare ranking by need, by population or by raw counts, with an equity floor for GIDAs.", "target"),
        html.Div(id="pri-kpis", className="grid g-kpi"),
        html.Div([
            card([
                *[_slider(k) for k in ri.INDICATORS],
                html.Hr(style={"border": "none", "borderTop": "1px solid #E3E9F0", "margin": "14px 0"}),
                html.Div([html.Span("Mobile CXR + dengue response teams"), html.B(id="pri-units-label")], className="slider-head"),
                dcc.Slider(id="pri-units", min=3, max=20, step=1, value=10, marks={3: "3", 10: "10", 20: "20"}),
                html.Label("Send teams in order of", className="control-label mt"),
                dcc.RadioItems(id="pri-by", options=[{"label": f" {v}", "value": k} for k, v in ri.RANK_BY.items()],
                               value="score", inputStyle={"marginRight": "6px"}, labelStyle={"display": "block", "fontSize": "13px", "padding": "2px 0"}),
                html.Div([html.Span("Equity floor: minimum share of teams for GIDAs"), html.B(id="pri-floor-label")],
                         className="slider-head mt"),
                dcc.Slider(id="pri-floor", min=0, max=60, step=10, value=30, marks={0: "off", 30: "30%", 60: "60%"}),
                html.Button("Reset weights", id="pri-reset", className="btn mt"),
            ], title="Your priorities", subtitle="Weights are relative; they need not add to 100"),
            card(graph("pri-map", height=560), title="Risk score and allocation",
                 subtitle="Darker = higher score · ★ = team allocated · hover for the explanation"),
        ], className="grid g-12"),
        html.Div([
            card(graph("pri-bars", height=520), title="Top 15 LGUs: what makes up each score",
                 subtitle="Stacked points by indicator, so the ranking can be explained to a mayor"),
            card(dash_table.DataTable(id="pri-table", page_size=12, sort_action="native",
                                      columns=[{"name": "#", "id": "rank"}, {"name": "LGU", "id": "lgu"},
                                               {"name": "Score", "id": "score"}, {"name": "Team", "id": "team"},
                                               {"name": "Why", "id": "why"}], **TABLE_STYLE),
                 title="Ranked list with reasons", subtitle="Share this with the decision-makers"),
        ], className="grid g-2"),
    ])


@callback(Output({"t": "w", "k": ALL}, "value"), Input("pri-reset", "n_clicks"), prevent_initial_call=True)
def _reset(_):
    return [ri.DEFAULT_WEIGHTS[k] for k in ri.INDICATORS]


@callback(Output("pri-kpis", "children"), Output("pri-map", "figure"), Output("pri-bars", "figure"),
          Output("pri-table", "data"), Output({"t": "wlabel", "k": ALL}, "children"), Output("pri-units-label", "children"), Output("pri-floor-label", "children"),
          Input({"t": "w", "k": ALL}, "value"), Input("pri-units", "value"), Input("pri-floor", "value"), Input("pri-by", "value"))
def _update(ws, units, floor, by):
    weights = dict(zip(ri.INDICATORS, ws))
    s = ri.allocate(ri.score(results().indicators, weights), units, (floor or 0) / 100, by or "score")
    s = s.sort_values("rank")
    s["why"] = s.apply(ri.explain, axis=1)
    alloc = s[s.allocated]
    pop_share_gida = s.loc[s.gida, "population"].sum() / s.population.sum()
    unit_share_gida = alloc.gida.mean() if len(alloc) else 0
    kpis = [kpi("Teams allocated", str(len(alloc)), f"to {len(alloc)} LGUs", "target"),
            kpi("People in allocated LGUs", f"{alloc.population.sum() / 1e6:.2f}M", f"{alloc.population.sum() / s.population.sum():.0%} of the peninsula"),
            kpi("Teams to GIDAs", f"{unit_share_gida:.0%}", f"GIDAs hold {pop_share_gida:.0%} of the population",
                tone="good" if unit_share_gida >= pop_share_gida else "alert"),
            kpi("Missed TB cases covered", f"{alloc.missing_cases.sum():,.0f}", f"of {s.missing_cases.sum():,.0f} estimated")]

    cd = np.stack([s.lgu, s.score, s["rank"], s.why, np.where(s.gida, "GIDA", "Non-GIDA"),
                   np.where(s.allocated, "Team allocated", "No team")], axis=1)
    mp = choropleth(ds.geojson(), s, "score", hover=None, zmin=0, zmax=max(60, s.score.max()), colorbar_title="Score", height=560)
    mp.update_traces(customdata=cd, hovertemplate="<b>%{customdata[0]}</b> · #%{customdata[2]} · %{customdata[4]}<br>"
                     "Score <b>%{customdata[1]:.0f}</b> · %{customdata[5]}<br>%{customdata[3]}<extra></extra>")
    mp.add_trace(go.Scattergeo(lon=alloc.lon, lat=alloc.lat, mode="markers", hoverinfo="skip", showlegend=False,
                               marker=dict(symbol="star", size=17, color="#FFC83D", line=dict(color="#0F2A4A", width=1.2))))

    top = s.head(15).iloc[::-1]
    bars = go.Figure()
    for k, (name, _) in ri.INDICATORS.items():
        bars.add_trace(go.Bar(y=top.lgu + np.where(top.gida, "  (GIDA)", ""), x=top[f"c_{k}"], orientation="h", name=name,
                              marker_color=COLORS[k], marker_line=dict(color="white", width=1.5),
                              hovertemplate="%{y}<br>" + name + ": %{x:.1f} pts<extra></extra>"))
    bars.update_layout(barmode="stack", height=520, xaxis=dict(title="Score points (0-100)"),
                       legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left", traceorder="normal",
                                   entrywidth=0, font=dict(size=11.5)), margin=dict(l=4, r=10, t=56, b=4))
    data = s.assign(team=np.where(s.allocated, "★", ""), score=s.score.round(0))[["rank", "lgu", "score", "team", "why"]].to_dict("records")
    return kpis, mp, bars, data, [str(w) for w in ws], str(units), f"{floor}%" if floor else "off"
