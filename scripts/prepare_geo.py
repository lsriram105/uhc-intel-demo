"""Build data/geo/zamboanga_peninsula.geojson from faeldon/philippines-json-maps (MIT).

    git clone --depth 1 https://github.com/faeldon/philippines-json-maps.git /tmp/phmaps
    python scripts/prepare_geo.py /tmp/phmaps

Keeps the 71 LGUs of Zamboanga del Norte, Zamboanga del Sur (with Zamboanga City)
and Zamboanga Sibugay, and rewinds rings to the orientation Plotly/d3 expects
(exterior clockwise). With the opposite winding, each polygon fills the whole globe.
Also re-run it on an existing file:  python scripts/prepare_geo.py --rewind-only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "geo" / "zamboanga_peninsula.geojson"
PROVINCES = {907200000: "Zamboanga del Norte", 907300000: "Zamboanga del Sur", 908300000: "Zamboanga Sibugay"}


def _area(ring):
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1])) / 2


def _rewind_polygon(poly):
    out = []
    for i, ring in enumerate(poly):
        clockwise = _area(ring) < 0
        want_cw = i == 0  # exterior clockwise, holes counter-clockwise (d3 convention)
        out.append(ring if clockwise == want_cw else ring[::-1])
    return out


def rewind(geom):
    if geom["type"] == "Polygon":
        geom["coordinates"] = _rewind_polygon(geom["coordinates"])
    elif geom["type"] == "MultiPolygon":
        geom["coordinates"] = [_rewind_polygon(p) for p in geom["coordinates"]]
    return geom


def build(repo: Path) -> dict:
    feats = []
    for code, prov in PROVINCES.items():
        src = repo / "latest" / "geojson" / "provdists" / "lowres" / f"municities-provdist-{code}.0.001.json"
        for f in json.loads(src.read_text())["features"]:
            p = f["properties"]
            name = p["adm3_en"]
            f["properties"] = {"psgc": str(p["adm3_psgc"]), "lgu": name,
                               "province": "Zamboanga City" if name == "City of Zamboanga" else prov,
                               "is_city": p["geo_level"] == "City", "area_km2": p.get("area_km2")}
            feats.append(f)
    return {"type": "FeatureCollection", "features": feats}


if __name__ == "__main__":
    gj = json.loads(OUT.read_text()) if "--rewind-only" in sys.argv else build(Path(sys.argv[1]))
    for f in gj["features"]:
        rewind(f["geometry"])
    OUT.write_text(json.dumps(gj, separators=(",", ":")))
    print(f"Wrote {len(gj['features'])} LGUs to {OUT}")
