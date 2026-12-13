import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.models import risk_index
from uhcdemo.theme import SEQ_SCALE, choropleth, status_choropleth
from uhcdemo.ui import card, fmt, graph, icon, kpi

dash.register_page(__name__, path="/", name="Overview", order=0)

METRICS = {
    "score": ("Composite risk score (default weights)", "Score"),
    "missing_per_100k": ("Estimated missed TB cases per 100k", "per 100k"),
    "dengue": ("Dengue early-warning status", ""),
    "service_gaps": ("Number of service gaps (X-ray, ER, lab, dialysis <40 km)", "gaps"),
    "poverty_pct": ("Poverty incidence (%)", "%"),
}


def _frame():
    R = results()
    s = risk_index.score(R.indicators, risk_index.DEFAULT_WEIGHTS)
    df = s.merge(R.coverage[["psgc", "service_gaps", "has_xray", "has_er"]].rename(columns={"service_gaps": "sg"}), on="psgc")
    df = df.merge(R.dengue_status[["psgc", "last4_cases"]], on="psgc")
    df["service_gaps"] = df.sg
    return df


def layout():
    R = results()
    df = _frame()
    tb = R.tb
    st = R.dengue_status
    n_epi, n_alert = int((st.status == "Epidemic").sum()), int((st.status == "Alert").sum())
    clean = (R.facilities.dq_status == "Clean").mean() * 100
    top = df.iloc[0]

    def q(href, step, title, text, ico):
        return dcc.Link([html.Div(icon(ico, "#0B767D", 20), className="q-ico"),
                         html.Div([html.Div(step, className="q-step"), html.Div(title, className="q-title"),
                                   html.Div(text, className="q-text")])], href=href, className="qcard")

    worst_tb = tb.sort_values("missing_per_100k", ascending=False).iloc[0]
    top_dengue = st.sort_values("ratio_to_threshold", ascending=False).iloc[0]
    return html.Div([
        html.Div([
            html.Div([icon("activity", "#8FD9DB", 16), html.Span("AI in practice · public health demo")], className="kicker"),
            html.H1("From fragmented data to decisions a health office can defend"),
            html.P("One view of the Zamboanga Peninsula's 71 LGUs. AI cleans the facility master, estimates hidden TB "
                   "burden, warns of dengue four weeks ahead, ranks where to act first, and keeps people in the loop "
                   "on member records. Every number is explainable, and every decision stays with a person."),
            html.Div([html.Span(t, className="hero-tag") for t in
                      ["Predictive modelling", "Explainable risk scoring", "Human-in-the-loop", "Runs offline",
                       f"Data as of {ds.manifest().get('as_of_week_start')}"]], className="hero-tags"),
        ], className="hero"),
        html.Div([
            kpi("Population", fmt(R.lgus.population.sum()), f"{len(R.lgus)} LGUs · {int(R.lgus.gida.sum())} GIDA", "users"),
            kpi("Facility records", fmt(len(R.facilities)), f"{clean:.0f}% clean after AI validation", "building"),
            kpi("Missed TB cases", fmt(tb.missing_cases.sum()), f"2025 estimate · detection {tb.notified_cases.sum() / tb.expected_cases.sum() * 100:.0f}%", "lungs", tone="alert"),
            kpi("Dengue warnings", f"{n_epi} + {n_alert}", f"{n_epi} epidemic · {n_alert} alert LGUs this month", "bug", tone="alert"),
            kpi("Records to review", fmt(R.member_summary.get("Possible match", 0)), "Possible matches routed to staff", "copy"),
        ], className="grid g-kpi"),
        html.Div([
            card([
                dcc.Dropdown(id="home-metric", options=[{"label": v[0], "value": k} for k, v in METRICS.items()],
                             value="score", clearable=False, style={"marginBottom": "8px"}),
                graph("home-map", height=520),
            ], title="Peninsula at a glance", subtitle="Hover an LGU for detail. Boundaries: PSA/NAMRIA; values: synthetic."),
            card([
                q("/discover", "1 · Discover", "Who needs care?",
                  f"{int((R.facilities.dq_status != 'Clean').sum())} facility records flagged, including "
                  f"{int(R.facilities.duplicate_of.notna().sum())} duplicates, before mapping coverage.", "search"),
                q("/assess", "2 · Assess", "How big is the need?",
                  f"{worst_tb.lgu}: about {worst_tb.missing_per_100k:.0f} missed TB cases per 100k.", "activity"),
                q("/anticipate", "3 · Anticipate", "What is coming?",
                  f"{top_dengue.lgu} is at {top_dengue.ratio_to_threshold:.1f}× its dengue epidemic threshold.", "trend"),
                q("/prioritize", "4 · Prioritize", "Where do we act first?",
                  f"Top-ranked: {top.lgu} (score {top.score:.0f}). {risk_index.explain(top)}.", "target"),
                q("/integrity", "5 · Integrity", "Can we trust the records?",
                  f"{R.member_summary.get('Exact duplicate', 0)} exact duplicates removed; "
                  f"{R.member_summary.get('Possible match', 0)} possible matches left for people to decide.", "shield"),
            ], title="Five questions, answered with AI", subtitle="Click a question to open its workspace"),
        ], className="grid g-21"),
    ])


@callback(Output("home-map", "figure"), Input("home-metric", "value"))
def _map(metric):
    R, df = results(), _frame()
    gj = ds.geojson()
    cd = np.stack([df.lgu, df.province, df.score, df.missing_per_100k, df.status, df.service_gaps, df.poverty_pct,
                   np.where(df.gida, "GIDA", "Non-GIDA"), df.population], axis=1)
    tmpl = ("<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[7]} · pop %{customdata[8]:,}<br>"
            "Risk score <b>%{customdata[2]:.0f}</b><br>Missed TB /100k %{customdata[3]:.0f}<br>"
            "Dengue: %{customdata[4]}<br>Service gaps %{customdata[5]} · Poverty %{customdata[6]:.1f}%<extra></extra>")
    if metric == "dengue":
        return status_choropleth(gj, df, "status", tmpl, cd, height=520)
    fig = choropleth(gj, df, metric, hover=None, colorbar_title=METRICS[metric][1], height=520)
    fig.update_traces(customdata=cd, hovertemplate=tmpl)
    return fig
