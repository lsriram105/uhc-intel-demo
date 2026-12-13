"""Small layout components shared by all pages."""
from __future__ import annotations

from urllib.parse import quote

from dash import dcc, html

from .theme import STATUS, STATUS_ICON

# Icon paths in the style of Lucide (ISC licence), drawn as inline SVG so the app needs no icon CDN.
_ICON_PATHS = {
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "trend": '<path d="M22 7 13.5 15.5 8.5 10.5 2 17"/><path d="M16 7h6v6"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "building": '<rect x="4" y="2" width="16" height="20" rx="2"/><path d="M9 22v-4h6v4"/><path d="M8 6h.01M16 6h.01M12 6h.01M12 10h.01M12 14h.01M16 10h.01M16 14h.01M8 10h.01M8 14h.01"/>',
    "lungs": '<path d="M12 4v9"/><path d="M12 13c-1.5-1-3-2-4.5-5S5 3 4 6s-1 9 1 12 6 2 6-2v-3"/><path d="M12 13c1.5-1 3-2 4.5-5S19 3 20 6s1 9-1 12-6 2-6-2v-3"/>',
    "bug": '<path d="m8 2 1.88 1.88M14.12 3.88 16 2M9 7.13v-1a3 3 0 1 1 6 0v1"/><path d="M12 20c-3.3 0-6-2.7-6-6v-3a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v3c0 3.3-2.7 6-6 6"/><path d="M12 20v-9M6.53 9C4.6 8.8 3 7.1 3 5M6 13H2M3 21c0-2.1 1.7-3.9 3.8-4M20.97 5c0 2.1-1.6 3.8-3.5 4M22 13h-4M17.2 17c2.1.1 3.8 1.9 3.8 4"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
}


def icon(name: str, color: str = "currentColor", size: int = 18, cls: str = "icon") -> html.Img:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>')
    return html.Img(src="data:image/svg+xml;utf8," + quote(svg), className=cls, width=size, height=size, alt="")


def card(children, title=None, subtitle=None, cls="", right=None, id=None):
    head = None
    if title:
        head = html.Div([html.Div([html.H3(title, className="card-title"),
                                   html.P(subtitle, className="card-sub") if subtitle else None]),
                         html.Div(right) if right else None], className="card-head")
    kw = {"id": id} if id else {}
    return html.Div([head, *(children if isinstance(children, list) else [children])], className=f"card {cls}", **kw)


def kpi(label, value, note=None, ico=None, tone="default", id=None):
    kw = {"id": id} if id else {}
    return html.Div([
        html.Div([icon(ico, "#0B767D", 18) if ico else None, html.Span(label)], className="kpi-label"),
        html.Div(value, className="kpi-value", **kw),
        html.Div(note, className="kpi-note") if note else None,
    ], className=f"kpi kpi-{tone}")


def status_pill(status: str):
    return html.Span([html.Span(STATUS_ICON.get(status, "●"), className="pill-ico"), status],
                     className="pill", style={"--pill": STATUS.get(status, "#888")})


def page_header(kicker, title, lede, ico):
    return html.Div([
        html.Div([icon(ico, "#00A3A8", 16), html.Span(kicker)], className="kicker"),
        html.H1(title, className="page-title"),
        html.P(lede, className="page-lede"),
    ], className="page-header")


def model_card(title, items, caveat):
    return card([
        html.Dl([x for k, v in items for x in (html.Dt(k), html.Dd(v))], className="model-dl"),
        html.Div([icon("info", "#5F6F80", 15), html.Span(caveat)], className="caveat"),
    ], title=title, subtitle="Model card", cls="model-card")


def graph(id=None, figure=None, height=None, **kw):
    from .theme import GRAPH_CONFIG
    style = {"height": f"{height}px"} if height else None
    args = {"config": GRAPH_CONFIG, "style": style, **kw}
    if id:
        args["id"] = id
    if figure is not None:
        args["figure"] = figure
    return dcc.Graph(**args)


def fmt(n, digits=0):
    if n is None:
        return "–"
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:,.{digits}f}"


TABLE_STYLE = dict(
    style_as_list_view=True,
    style_header={"backgroundColor": "#F6F8FB", "fontWeight": 600, "color": "#5F6F80", "fontSize": "12px",
                  "border": "none", "borderBottom": "1px solid #E3E9F0", "padding": "10px 10px", "textAlign": "left"},
    style_cell={"fontSize": "13px", "padding": "9px 10px", "border": "none", "borderBottom": "1px solid #EEF2F6",
                "textAlign": "left", "whiteSpace": "normal", "height": "auto", "color": "#1B2B3A",
                "fontFamily": "Inter, 'Segoe UI', system-ui, sans-serif", "maxWidth": "420px"},
    style_table={"overflowX": "auto"},
    style_data_conditional=[{"if": {"state": "selected"}, "backgroundColor": "#E3F4F4", "border": "none"},
                            {"if": {"state": "active"}, "backgroundColor": "#E3F4F4", "border": "none"}],
)
