"""Colours, chart template and map helpers (one place to re-brand)."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

NAVY = "#0F2A4A"
INK = "#1B2B3A"
MUTED = "#5F6F80"
GRID = "#E6ECF2"
SURFACE = "#FFFFFF"

# categorical (validated: lightness, chroma, CVD separation) - fixed order, never cycled
SERIES = ["#00A3A8", "#3E6FD8", "#F07C2A", "#9A5BD6", "#D6457F"]
TEAL, BLUE, ORANGE, VIOLET, MAGENTA = SERIES
# sequential single-hue ramp (teal), light -> dark
SEQ = ["#E3F4F4", "#B5E2E3", "#7FCDD0", "#45B3B8", "#14969C", "#0B767D", "#0A5560"]
SEQ_SCALE = [[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)]
# status (reserved, always shown with an icon + label)
STATUS = {"Expected": "#2E9E5B", "Clean": "#2E9E5B", "Alert": "#F2A900", "Review": "#F2A900",
          "Epidemic": "#D64545", "Fix before use": "#D64545"}
STATUS_ICON = {"Expected": "●", "Clean": "●", "Alert": "▲", "Review": "▲", "Epidemic": "◆", "Fix before use": "◆"}

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Arial, sans-serif"

pio.templates["uhc"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=12.5, color=INK),
    colorway=SERIES,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=8, r=8, t=8, b=8),
    xaxis=dict(automargin=True, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    yaxis=dict(automargin=True, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=INK, size=12.5)),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=MUTED), bgcolor="rgba(0,0,0,0)"),
    bargap=0.28,
))
pio.templates.default = "uhc"

GRAPH_CONFIG = {"displaylogo": False, "topojsonURL": "/assets/topojson/",  # bundled: no CDN needed
                 "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
                "toImageButtonOptions": {"format": "png", "scale": 2}}


def base_map(fig: go.Figure, height: int = 460) -> go.Figure:
    """Offline-friendly map: boundaries only, no tile server (works on venue Wi-Fi or none)."""
    fig.update_geos(fitbounds="locations", visible=False, resolution=110, projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), dragmode=False)
    return fig


def choropleth(gj, df, z, *, hover, colorscale=SEQ_SCALE, zmin=None, zmax=None, colorbar_title="", height=460,
               showscale=True):
    fig = go.Figure(go.Choropleth(
        geojson=gj, featureidkey="properties.psgc", locations=df["psgc"], z=df[z],
        colorscale=colorscale, zmin=zmin, zmax=zmax, marker_line_color="white", marker_line_width=0.7,
        customdata=df[hover].to_numpy() if isinstance(hover, list) else None,
        hovertemplate=None, showscale=showscale,
        colorbar=dict(title=dict(text=colorbar_title, side="right", font=dict(size=11, color=MUTED)),
                      thickness=10, len=0.6, x=0.98, outlinewidth=0, tickfont=dict(color=MUTED, size=10)),
    ))
    return base_map(fig, height)


def status_choropleth(gj, df, status_col, hover_tmpl, customdata, height=460, order=("Expected", "Alert", "Epidemic")):
    codes = {s: i for i, s in enumerate(order)}
    n = len(order)
    scale = []
    for i, s in enumerate(order):
        scale += [[i / n, STATUS[s]], [(i + 1) / n, STATUS[s]]]
    fig = go.Figure(go.Choropleth(
        geojson=gj, featureidkey="properties.psgc", locations=df["psgc"], z=df[status_col].map(codes),
        zmin=0, zmax=n, colorscale=scale, showscale=False, marker_line_color="white", marker_line_width=0.7,
        customdata=customdata, hovertemplate=hover_tmpl))
    for st in order:  # legend entries (colour + icon + label, never colour alone)
        fig.add_trace(go.Scattergeo(lon=[None], lat=[None], mode="markers", name=f"{STATUS_ICON[st]} {st}",
                                    marker=dict(size=12, symbol="square", color=STATUS[st]), hoverinfo="skip"))
    fig = base_map(fig, height)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom"))
    return fig
