"""Smoke tests: models run, outputs are sane, every page renders.   pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uhcdemo.engine import results  # noqa: E402
from uhcdemo.models import risk_index  # noqa: E402


def test_models_produce_sane_outputs():
    r = results()
    assert len(r.lgus) == 71
    assert r.facilities.duplicate_of.notna().sum() >= 30          # planted duplicates are found
    assert (r.tb.expected_lo <= r.tb.expected_cases).all()
    assert (r.tb.expected_cases <= r.tb.expected_hi).all()
    assert (r.forecast.p10 <= r.forecast.p50 + 1e-9).all() and (r.forecast.p50 <= r.forecast.p90 + 1e-9).all()
    assert all(v["mae_model"] < v["mae_naive"] for v in r.dengue_model.backtest.values())
    assert set(r.dengue_status.status) <= {"Expected", "Alert", "Epidemic"}
    assert r.member_summary.get("Possible match", 0) == len(r.pairs)


def test_allocation_respects_equity_floor():
    s = risk_index.score(results().indicators, risk_index.DEFAULT_WEIGHTS)
    for by in risk_index.RANK_BY:
        a = risk_index.allocate(s, 10, gida_min_share=0.4, by=by)
        assert a.allocated.sum() == 10
        assert a.loc[a.allocated, "gida"].sum() >= 4


def test_every_page_layout_builds():
    import app  # noqa: F401  (registers pages)
    import dash
    for page in dash.page_registry.values():
        layout = page["layout"]
        assert (layout() if callable(layout) else layout) is not None
