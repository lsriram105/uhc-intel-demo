"""UHC Health Intelligence - public health AI demo (Dash).

Local:   python app.py            -> http://127.0.0.1:8050
Azure:   gunicorn --bind=0.0.0.0:8000 --timeout 600 --preload app:server
"""
from __future__ import annotations

import logging
import os

import dash
from dash import Input, Output, dcc, html

from uhcdemo import datasource as ds
from uhcdemo.engine import results
from uhcdemo.ui import icon

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Train / load all models once, before gunicorn forks workers (--preload).
results()

app = dash.Dash(
    __name__, use_pages=True, title="UHC Health Intelligence · Demo", update_title=None,
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server  # WSGI entry point for gunicorn / Azure App Service

NAV = [("/", "Overview", "grid"), ("/discover", "Discover", "search"), ("/assess", "Assess", "activity"),
       ("/anticipate", "Anticipate", "trend"), ("/prioritize", "Prioritize", "target"),
       ("/integrity", "Integrity", "shield"), ("/about", "Data & method", "database")]
QUESTION = {"/discover": "Who needs care?", "/assess": "How big is the need?", "/anticipate": "What is coming?",
            "/prioritize": "Where do we act first?", "/integrity": "Can we trust the records?"}

as_of = ds.manifest().get("as_of_week_start", "")

sidebar = html.Aside([
    html.Div([
        html.Div("IQVIA", className="brand-word"),
        html.Div("UHC Health Intelligence", className="brand-sub"),
    ], className="brand"),
    html.Nav([
        dcc.Link([icon(ico, "#BFD3E6", 18), html.Div([html.Span(label, className="nav-label"),
                                                      html.Span(QUESTION.get(href, ""), className="nav-q")])],
                 href=href, id=f"nav-{label.split()[0].lower()}", className="nav-link")
        for href, label, ico in NAV
    ], className="nav"),
    html.Div([
        html.Div("Zamboanga Peninsula · 71 LGUs", className="side-meta-strong"),
        html.Div(f"Data as of week starting {as_of}", className="side-meta"),
        html.Div(f"Backend: {ds.get_source().name}", className="side-meta"),
    ], className="side-foot"),
], className="sidebar")

topbar = html.Div([
    html.Div([html.Span("●", className="live-dot"), "Demonstration build"], className="top-left"),
    html.Div([html.Span("SYNTHETIC DATA", className="synthetic-badge"),
              html.Span("Not real IQVIA, DOH or PhilHealth figures", className="top-note")], className="top-right"),
], className="topbar")

app.layout = html.Div([
    dcc.Location(id="url"),
    sidebar,
    html.Main([topbar, html.Div(dash.page_container, className="content"),
               html.Footer("AI helps answer the question; the guardrail protects people; the decision stays with you.  "
                           "· Built with Dash + scikit-learn · Synthetic data for demonstration only.",
                           className="footer")], className="main"),
], className="shell")


@app.callback([Output(f"nav-{label.split()[0].lower()}", "className") for _, label, _ in NAV], Input("url", "pathname"))
def _active(path):
    path = path or "/"
    return ["nav-link active" if path == href else "nav-link" for href, _, _ in NAV]


if __name__ == "__main__":
    app.run(debug=os.getenv("DASH_DEBUG", "0") == "1", host="0.0.0.0", port=int(os.getenv("PORT", 8050)))
