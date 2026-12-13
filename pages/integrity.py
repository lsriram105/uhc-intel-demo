import dash
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dash_table, dcc, html

from uhcdemo.engine import results
from uhcdemo.theme import BLUE, MUTED, SERIES, STATUS, TEAL, VIOLET
from uhcdemo.ui import TABLE_STYLE, card, fmt, graph, kpi, page_header

dash.register_page(__name__, path="/integrity", name="Integrity", order=5)

STEPS = [("1", "Pre-process", "Normalise case, punctuation, abbreviations (MA. → MARIA)"),
         ("2", "Validate", "Exclude missing or future birth dates and invalid names"),
         ("3", "Match", "Exact key on 5 fields; fuzzy scores within sex + birth-year blocks"),
         ("4", "Classify", "Exact duplicate · possible match · unique"),
         ("5", "Retain", "Every record keeps a plain-English reason code")]
ORDER = [("Unique", TEAL), ("Exact duplicate", BLUE), ("Data-quality exclusion", "#8A99A8"), ("Possible match", "#F2A900")]
FIELDS = [("last_name", "Last name"), ("first_name", "First name"), ("middle_name", "Middle name"),
          ("dob", "Date of birth"), ("sex", "Sex"), ("address", "Address"), ("dataset", "Source dataset")]


def layout():
    R = results()
    s, pairs = R.member_summary, R.pairs
    total = sum(s.values())
    bar = go.Figure()
    for name, col in ORDER:
        v = s.get(name, 0)
        bar.add_trace(go.Bar(x=[v], y=["Records"], orientation="h", name=f"{name} ({v:,})", marker_color=col,
                             marker_line=dict(color="white", width=2), hovertemplate=f"{name}: {v:,} ({v / total:.0%})<extra></extra>"))
    bar.update_layout(barmode="stack", height=130, xaxis=dict(visible=False, range=[0, total]), yaxis=dict(visible=False),
                      legend=dict(y=1.25), margin=dict(l=0, r=0, t=34, b=0))
    return html.Div([
        page_header("5 · Integrity", "One member, one PIN, with people in the loop",
                    "Duplicate and ghost members inflate coverage figures and open the door to duplicate payments. "
                    "AI removes exact duplicates and explains every decision, but it never merges a possible "
                    "match by itself: those go to staff.", "shield"),
        html.Div([html.Div([html.Div(f"STEP {n}", className="step-n"), html.Div(t, className="step-t"),
                            html.Div(d, className="step-d")], className="step") for n, t, d in STEPS], className="pipeline"),
        html.Div([
            kpi("Records tested", fmt(total), "From 4 source datasets (synthetic)", "database"),
            kpi("Unique members", fmt(s.get("Unique", 0)), "Clean registry", tone="good"),
            kpi("Exact duplicates", fmt(s.get("Exact duplicate", 0)), "Removed, with reason code"),
            kpi("Data-quality exclusions", fmt(s.get("Data-quality exclusion", 0)), "Missing or invalid fields"),
            kpi("Routed to people", fmt(len(pairs)), "Possible matches for review", tone="alert"),
        ], className="grid g-kpi"),
        card(graph(figure=bar, height=130), title="Where every record ended up",
             subtitle="100% explainable: each record carries a reason code"),
        html.Div([
            card(dash_table.DataTable(
                id="int-pairs", page_size=8, row_selectable="single", selected_rows=[0], sort_action="native",
                data=pairs.to_dict("records"),
                columns=[{"name": "Pair", "id": "pair_id"}, {"name": "Score", "id": "score"},
                         {"name": "Why it might be the same person", "id": "why"}], **TABLE_STYLE),
                title="Review queue", subtitle="Select a pair to compare"),
            card([html.Div(id="int-compare"),
                  html.Div([html.Button("Same person: merge", id="int-merge", className="btn btn-primary"),
                            html.Button("Different people: keep both", id="int-keep", className="btn"),
                            html.Button("Not sure: escalate", id="int-esc", className="btn")], className="btn-row"),
                  html.Div(id="int-progress", className="insight mt")],
                 title="Side-by-side comparison", subtitle="Differences highlighted. The decision is yours."),
        ], className="grid g-12"),
        card(dash_table.DataTable(id="int-records", page_size=8, filter_action="native", sort_action="native",
                                  data=R.members.assign(dob=R.members.dob.dt.strftime("%Y-%m-%d"))
                                  [["record_id", "last_name", "first_name", "dob", "dataset", "status", "reason"]].to_dict("records"),
                                  columns=[{"name": c.replace("_", " ").title(), "id": c} for c in
                                           ["record_id", "last_name", "first_name", "dob", "dataset", "status", "reason"]],
                                  **TABLE_STYLE),
             title="Every record, with its reason code", subtitle="Type in the filter row to search, e.g. 'Possible' in Status"),
        dcc.Store(id="int-decisions", data={}),
    ])


@callback(Output("int-decisions", "data"), Output("int-pairs", "selected_rows"),
          Input("int-merge", "n_clicks"), Input("int-keep", "n_clicks"), Input("int-esc", "n_clicks"),
          State("int-pairs", "selected_rows"), State("int-pairs", "derived_virtual_data"), State("int-decisions", "data"),
          prevent_initial_call=True)
def _decide(_m, _k, _e, sel, rows, decisions):
    if not sel or not rows:
        return decisions, sel
    label = {"int-merge": "Merged", "int-keep": "Kept separate", "int-esc": "Escalated"}[ctx.triggered_id]
    decisions = dict(decisions or {})
    decisions[rows[sel[0]]["pair_id"]] = label
    nxt = min(sel[0] + 1, len(rows) - 1)
    return decisions, [nxt]


@callback(Output("int-compare", "children"), Output("int-progress", "children"),
          Input("int-pairs", "selected_rows"), Input("int-decisions", "data"), State("int-pairs", "derived_virtual_data"))
def _compare(sel, decisions, rows):
    R = results()
    pairs = R.pairs
    if pairs.empty:
        return html.P("No possible matches."), ""
    p = pd.Series(rows[sel[0]]) if rows and sel else pairs.iloc[0]
    m = R.members.set_index("record_id")
    a, b = m.loc[p.record_a], m.loc[p.record_b]
    def val(r, f):
        v = r[f]
        return v.strftime("%Y-%m-%d") if hasattr(v, "strftime") and not pd.isna(v) else ("" if pd.isna(v) else str(v))
    body = [html.Tr([html.Td(lbl, className="field"),
                     html.Td(val(a, f), className="diff" if val(a, f) != val(b, f) and f != "dataset" else ""),
                     html.Td(val(b, f), className="diff" if val(a, f) != val(b, f) and f != "dataset" else "")])
            for f, lbl in FIELDS]
    decisions = decisions or {}
    done = len(decisions)
    counts = pd.Series(list(decisions.values())).value_counts().to_dict() if done else {}
    status = decisions.get(p.pair_id)
    compare = [html.Table([html.Thead(html.Tr([html.Th("Field"), html.Th(p.record_a), html.Th(p.record_b)])),
                           html.Tbody(body)], className="compare"),
               html.Div([html.B(f"Match score {p.score:.0f}/100. "), p.why,
                         html.Span(f"  ·  Decision: {status}" if status else "")], className="reason")]
    prog = [html.B(f"{done} of {len(pairs)} reviewed. "),
            html.Span(" · ".join(f"{k}: {v}" for k, v in counts.items()) if counts else
                      "Decisions are logged with the reviewer's name in a production system.")]
    return compare, prog
