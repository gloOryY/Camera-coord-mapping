"""
predict.py — интерфейс предсказания координат

Использование как модуль:
    from predict import predict
    x_door2, y_door2 = predict(x=743.96, y=524.59, source="top")

CLI — одна точка:
    python solution/predict.py 743.96 524.59 top

CLI — оценка на val-сплите:
    python solution/predict.py --evaluate
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Literal, Tuple

import numpy as np
from sklearn.pipeline import Pipeline

_SOLUTION_DIR   = Path(__file__).parent
_ARTIFACTS_PATH = _SOLUTION_DIR / "artifacts" / "models.pkl"
_DEFAULT_ROOT   = _SOLUTION_DIR.parent
_DEFAULT_SPLIT  = _DEFAULT_ROOT / "split.json"

_cache: Dict[str, Pipeline] = {}


def _get_models() -> Dict[str, Pipeline]:
    if not _cache:
        if not _ARTIFACTS_PATH.exists():
            raise FileNotFoundError(
                f"Артефакты не найдены: {_ARTIFACTS_PATH}\n"
                "Сначала запустите: python solution/train.py"
            )
        with open(_ARTIFACTS_PATH, "rb") as f:
            data = pickle.load(f)
        _cache.update(data["models"])
    return _cache


def predict(
    x: float,
    y: float,
    source: Literal["top", "bottom"],
) -> Tuple[float, float]:
    # Маппинг пиксельной координаты из top/bottom камеры на кадр door2
    if source not in ("top", "bottom"):
        raise ValueError(f"source должен быть 'top' или 'bottom', получено: '{source}'")
    models = _get_models()
    pt   = np.array([[float(x), float(y)]], dtype=np.float64)
    pred = models[source].predict(pt)[0]
    return float(pred[0]), float(pred[1])


def evaluate(data_root: str, split_json: str, split_key: str = "val") -> Dict[str, float]:
    from train import load_correspondences, compute_med
    with open(split_json, encoding="utf-8") as f:
        split = json.load(f)
    models  = _get_models()
    results = {}
    for camera in ("top", "bottom"):
        X, Y = load_correspondences(data_root, split[split_key], camera)
        if len(X) == 0:
            continue
        med = compute_med(models[camera], X, Y)
        key = f"{camera}_to_door2"
        results[key] = round(med, 4)
        print(f"  {key:30s}  MED = {med:.2f} px  (n={len(X)})")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("x",      type=float, nargs="?")
    parser.add_argument("y",      type=float, nargs="?")
    parser.add_argument("source", nargs="?", choices=["top", "bottom"])
    parser.add_argument("--evaluate",  action="store_true")
    parser.add_argument("--data_root", default=str(_DEFAULT_ROOT))
    parser.add_argument("--split",     default=str(_DEFAULT_SPLIT))
    parser.add_argument("--split_key", default="val", choices=["train", "val"])
    parser.add_argument("--output",    default=str(_SOLUTION_DIR / "metrics.json"))
    args = parser.parse_args()

    if args.evaluate:
        import sys
        sys.path.insert(0, str(_SOLUTION_DIR))
        print(f"\nОценка на сплите '{args.split_key}':")
        results = evaluate(args.data_root, args.split, args.split_key)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Метрики сохранены → {args.output}")
    elif args.x is not None:
        x_pred, y_pred = predict(args.x, args.y, args.source)
        print(f"({x_pred:.2f}, {y_pred:.2f})")
    else:
        parser.print_help()
