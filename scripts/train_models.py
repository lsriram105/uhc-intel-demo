"""Train every model and write the cache to data/model_cache (run before deploying).

    python scripts/train_models.py
"""
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from uhcdemo import engine  # noqa: E402

shutil.rmtree(engine.CACHE, ignore_errors=True)
r = engine.results()
bt = r.dengue_model.backtest
print(f"TB model CV error {r.tb_model.cv_mae:.0f} vs baseline {r.tb_model.cv_baseline_mae:.0f} per 100k")
print("Dengue backtest:", {h: f"MAE {v['mae_model']:.2f} vs naive {v['mae_naive']:.2f}, 80% coverage {v['coverage80']:.0%}"
                           for h, v in bt.items()})
print(f"Cache written to {engine.CACHE}")
