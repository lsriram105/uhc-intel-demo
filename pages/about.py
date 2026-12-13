import dash
from dash import dash_table, html

from uhcdemo import datasource as ds
from uhcdemo.ui import TABLE_STYLE, card, page_header

dash.register_page(__name__, path="/about", name="Data & method", order=6)

ARCH = """  Data sources                      Models (scikit-learn, rapidfuzz)        Workspaces (Dash)
  ─────────────────────────         ─────────────────────────────────        ──────────────────
  Provider universe     ───────►    Validation rules + Isolation Forest ──►  Discover
  TB screening (CXR+AI) ───────►    Poisson GBM + quantile range        ──►  Assess
  Dengue + rainfall     ───────►    Poisson GBM per horizon + NB range  ──►  Anticipate
  LGU master            ───────►    Explainable index + fair allocation ──►  Prioritize
  Member registry       ───────►    5-step matching with reason codes   ──►  Integrity

  DATA_BACKEND = local (CSV) | azure_blob | sql      Models cached in data/model_cache (joblib)"""

TABLES = [("lgus", "LGU master: population, poverty, travel time, GIDA flag", "PSA, DOH, LGU"),
          ("facilities", "Provider universe with services, beds, licence", "IQVIA provider data, DOH NHFR, PhilHealth"),
          ("tb_screening", "Active case-finding events (portable CXR + AI)", "NTP, partners"),
          ("tb_notifications", "Annual notified TB cases per LGU", "NTP / ITIS"),
          ("dengue_weekly", "Weekly dengue cases and rainfall per LGU", "PIDSR / ESR, PAGASA"),
          ("members", "Member records from 4 source datasets", "PhilHealth (masked)")]


def layout():
    m = ds.manifest()
    rows = [{"table": t, "rows": f"{m.get('rows', {}).get(t, len(ds.table(t))):,}", "what": w, "real": r} for t, w, r in TABLES]
    return html.Div([
        page_header("Data & method", "What is under the hood",
                    "Every dataset in this demo is synthetic, generated with a fixed seed so the demo is repeatable. "
                    "The LGU boundaries are real. The data layer is built so real tables can replace the synthetic "
                    "ones without changing the app.", "database"),
        card(html.Div(ARCH, className="arch"), title="Architecture"),
        html.Div([
            card(dash_table.DataTable(data=rows, columns=[{"name": "Table", "id": "table"}, {"name": "Rows", "id": "rows"},
                                                          {"name": "Contents", "id": "what"},
                                                          {"name": "Real-world source it stands in for", "id": "real"}],
                                      **TABLE_STYLE),
                 title="Tables", subtitle=f"Backend in use: {ds.get_source().name} · generated as of {m.get('as_of_week_start')}"),
            card([
                html.Ul([
                    html.Li("Synthetic data only, labelled on every page. No personal or confidential records."),
                    html.Li("Every model output has a range or a reason code; nothing is a black box."),
                    html.Li("AI flags, people decide: no record is merged or removed without a person."),
                    html.Li("Each model page shows its validation result and its limits."),
                    html.Li("Equity check on allocation, so GIDAs are not crowded out by large cities."),
                ], className="insight"),
                html.P("Boundaries: PSA/NAMRIA via faeldon/philippines-json-maps (MIT licence).", className="small muted mt"),
            ], title="Responsible AI", subtitle="Guardrails built into the demo"),
        ], className="grid g-21"),
    ])
