import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dash_table, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.theme import GRID, MUTED, SERIES, STATUS, base_map, choropleth
from uhcdemo.ui import TABLE_STYLE, card, fmt, graph, kpi, model_card, page_header

dash.register_page(__name__, path="/discover", name="Discover", order=1)

TYPE_ORDER = ["Hospital", "Rural Health Unit", "Dialysis Clinic", "Private Clinic", "Pharmacy", "Barangay Health Station"]
TYPE_COLOR = dict(zip(TYPE_ORDER, SERIES + ["#8A99A8"]))
SERVICES = {"any": "Any service", "svc_xray": "X-ray", "svc_er": "Emergency room", "svc_dialysis": "Dialysis",
            "svc_cxr_ai": "Portable CXR with AI", "svc_lab": "Laboratory", "svc_tb_dots": "TB-DOTS"}
SHORT = {"Licence expired": "Licence expired", "Unusual facility profile (anomaly model)": "Unusual profile (AI)",
         "Likely duplicate": "Likely duplicate", "Record not updated in 2+ years": "Stale record (2+ yrs)",
         "Missing coordinates": "Missing coordinates", "Coordinates outside the region (possible lat/lon swap)": "Outside region",
         "Dialysis listed at a BHS": "Dialysis at a BHS", "Bed count implausible for facility type": "Implausible beds",
         "Negative bed count": "Negative beds"}
COVER = {"service_gaps": ("Service gaps (0-4)", "gaps"), "km_to_dialysis": ("Distance to nearest dialysis (km)", "km"),
         "beds_per_10k": ("Hospital beds per 10,000", "beds")}


def layout():
    R = results()
    f = R.facilities
    n_dup = int(f.duplicate_of.notna().sum())
    provinces = sorted(f.province.unique())
    rule_counts = (f[f.dq_status != "Clean"].dq_reasons.str.split("; ").explode()
                   .str.replace(r" of FAC-\d+ \(.*\)", "", regex=True).map(lambda r: SHORT.get(r, r))
                   .value_counts().sort_values())
    rules = go.Figure(go.Bar(x=rule_counts.values, y=rule_counts.index, orientation="h", marker_color=SERIES[0],
                             marker_cornerradius=4, text=rule_counts.values, textposition="outside",
                             hovertemplate="%{y}: %{x} records<extra></extra>"))
    rules.update_traces(cliponaxis=False)
    rules.update_layout(height=330, xaxis=dict(showgrid=False, visible=False, range=[0, rule_counts.max() * 1.15]),
                        yaxis=dict(tickfont=dict(size=12.5, color="#1B2B3A")), margin=dict(l=4, r=34, t=4, b=4))
    return html.Div([
        page_header("1 · Discover", "Who needs care, and who can serve them?",
                    "Before any analysis, AI validates the provider universe: it catches duplicates, impossible "
                    "values, expired licences and odd profiles, each with a reason a person can check. Coverage "
                    "maps are built only from records that pass.", "search"),
        html.Div([
            kpi("Records in universe", fmt(len(f)), "Facility master (synthetic)", "building"),
            kpi("Clean", fmt((f.dq_status == "Clean").sum()), f"{(f.dq_status == 'Clean').mean() * 100:.0f}% usable as-is", tone="good"),
            kpi("Fix before use", fmt((f.dq_status == "Fix before use").sum()), f"incl. {n_dup} likely duplicates", tone="alert"),
            kpi("Needs review", fmt((f.dq_status == "Review").sum()), "Expired licence, stale or unusual"),
        ], className="grid g-kpi"),
        html.Div([
            card([
                html.Div([
                    html.Div([html.Label("Province", className="control-label"),
                              dcc.Dropdown(id="disc-prov", options=[{"label": p, "value": p} for p in provinces],
                                           multi=True, placeholder="All provinces")], className="control"),
                    html.Div([html.Label("Facility types", className="control-label"),
                              dcc.Dropdown(id="disc-types", options=TYPE_ORDER, multi=True,
                                           value=["Hospital", "Rural Health Unit", "Dialysis Clinic"])], className="control"),
                ], className="controls"),
                html.Div([
                    html.Div([html.Label("Service offered", className="control-label"),
                              dcc.Dropdown(id="disc-svc", options=[{"label": v, "value": k} for k, v in SERVICES.items()],
                                           value="any", clearable=False)], className="control"),
                    html.Div([html.Label("Show", className="control-label"),
                              dcc.RadioItems(id="disc-show", options=[{"label": " All records", "value": "all"},
                                                                      {"label": " Flagged only", "value": "flag"}],
                                             value="all", inline=True, inputStyle={"marginLeft": "10px"})], className="control"),
                ], className="controls"),
                graph("disc-map", height=520),
            ], title="Provider universe", subtitle="Each dot is a facility · ✕ = fix before use · add types to see more"),
            card([dcc.Dropdown(id="disc-cover", options=[{"label": v[0], "value": k} for k, v in COVER.items()],
                               value="service_gaps", clearable=False, style={"marginBottom": "8px"}),
                  graph("disc-cover-map", height=600)],
                 title="Service coverage by LGU", subtitle="Built from validated records only"),
        ], className="grid g-2"),
        html.Div([
            html.Div([
                card(graph(figure=rules, height=330), title="What the validation caught",
                     subtitle="Records can trigger more than one rule"),
                model_card("Data-quality engine", [
                    ("Rules", "7 validation rules"),
                    ("Duplicates", "Fuzzy name match, same type, < 1.5 km"),
                    ("Anomalies", "Isolation Forest on facility profile"),
                    ("Output", "Status + plain-English reason per record"),
                ], "No record is deleted automatically. 'Fix before use' records are excluded from coverage maps "
                   "until a person corrects them at source."),
            ]),
            card([dash_table.DataTable(
                id="disc-table", page_size=10, sort_action="native", filter_action="native", export_format="csv",
                columns=[{"name": n, "id": i} for i, n in [("facility_id", "ID"), ("facility_name", "Facility"),
                                                         ("facility_type", "Type"), ("lgu", "LGU"),
                                                         ("dq_status", "Status"), ("dq_reasons", "Reason")]],
                style_data_conditional=TABLE_STYLE["style_data_conditional"] + [
                    {"if": {"filter_query": '{dq_status} = "Fix before use"', "column_id": "dq_status"}, "color": "#B4331F", "fontWeight": 700},
                    {"if": {"filter_query": '{dq_status} = "Review"', "column_id": "dq_status"}, "color": "#8A6100", "fontWeight": 700}],
                style_cell_conditional=[{"if": {"column_id": "dq_reasons"}, "width": "36%"},
                                        {"if": {"column_id": "facility_id"}, "width": "90px"},
                                        {"if": {"column_id": "dq_status"}, "width": "112px"}],
                **{k: v for k, v in TABLE_STYLE.items() if k != "style_data_conditional"})],
                title="Flagged records with reasons", subtitle="Filter, sort, or export to send back to data owners"),
        ], className="grid g-12"),
    ])


def _filtered(prov, types, svc, show):
    f = results().facilities
    if types:
        f = f[f.facility_type.isin(types)]
    if prov:
        f = f[f.province.isin(prov)]
    if svc and svc != "any":
        f = f[f[svc].astype(bool)]
    if show == "flag":
        f = f[f.dq_status != "Clean"]
    return f


@callback(Output("disc-map", "figure"), Output("disc-table", "data"),
          Input("disc-prov", "value"), Input("disc-types", "value"), Input("disc-svc", "value"), Input("disc-show", "value"))
def _update(prov, types, svc, show):
    f = _filtered(prov, types, svc, show)
    gj = ds.geojson()
    L = results().lgus
    fig = go.Figure(go.Choropleth(geojson=gj, featureidkey="properties.psgc", locations=L.psgc, z=np.zeros(len(L)),
                                  colorscale=[[0, "#E6EDF4"], [1, "#E6EDF4"]], showscale=False,
                                  marker_line_color="#B7C6D5", marker_line_width=0.7, hoverinfo="skip"))
    pts = f[f.lon.between(121.3, 124.4) & f.lat.between(6.6, 8.9)]
    for t in TYPE_ORDER[::-1]:
        d = pts[pts.facility_type == t]
        if d.empty:
            continue
        bhs = t == "Barangay Health Station"
        fig.add_trace(go.Scattergeo(
            lon=d.lon, lat=d.lat, mode="markers", name=t,
            marker=dict(size=4 if bhs else (11 if t == "Hospital" else 8), color=TYPE_COLOR[t],
                        opacity=0.55 if bhs else 0.92, line=dict(width=0 if bhs else 1, color="white"),
                        symbol=["x" if s == "Fix before use" else "circle" for s in d.dq_status]),
            customdata=np.stack([d.facility_name, d.lgu, d.dq_status, d.dq_reasons.replace("", "No issues found")], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Status: %{customdata[2]}<br>%{customdata[3]}<extra>" + t + "</extra>"))
    base_map(fig, 520)
    fig.update_layout(legend=dict(orientation="h", y=-0.02, x=0, yanchor="top", traceorder="reversed"))
    tbl = f[f.dq_status != "Clean"].sort_values(["dq_status", "dq_flag_count"], ascending=[True, False])
    return fig, tbl[["facility_id", "facility_name", "facility_type", "lgu", "dq_status", "dq_reasons"]].to_dict("records")


@callback(Output("disc-cover-map", "figure"), Input("disc-cover", "value"))
def _cover(metric):
    c = results().coverage
    cd = np.stack([c.lgu, c.service_gaps, c.km_to_dialysis, c.beds_per_10k, np.where(c.has_xray, "Yes", "No"),
                   np.where(c.has_er, "Yes", "No"), c.facilities_clean], axis=1)
    fig = choropleth(ds.geojson(), c, metric, hover=None, colorbar_title=COVER[metric][1], height=600)
    fig.update_traces(customdata=cd, hovertemplate="<b>%{customdata[0]}</b><br>Service gaps %{customdata[1]}<br>"
                      "Nearest dialysis %{customdata[2]} km<br>Beds /10k %{customdata[3]}<br>X-ray %{customdata[4]} · "
                      "ER %{customdata[5]}<br>%{customdata[6]} clean records<extra></extra>")
    return fig
