"""
train.py — обучение моделей маппинга: top→door2 и bottom→door2

Сравнивает три семейства моделей и выбирает лучшее по CV:
  PolyRidge  — полиномиальная регрессия + Ridge 
  KRR-RBF    — Kernel Ridge Regression с RBF-ядром
  MLP        — нейросеть (MLPRegressor)
"""

import argparse
import json
import pickle
import warnings
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

_SOLUTION_DIR  = Path(__file__).parent
_DEFAULT_ROOT  = _SOLUTION_DIR.parent
_DEFAULT_SPLIT = _DEFAULT_ROOT / "split.json"
ARTIFACTS_DIR  = _SOLUTION_DIR / "artifacts"
METRICS_PATH   = _SOLUTION_DIR / "metrics.json"
IMG_W, IMG_H   = 3200, 1800


# загрузка данных 

def load_correspondences(
    data_root: str,
    session_paths: List[str],
    camera: str,
) -> Tuple[np.ndarray, np.ndarray]:
    X_list, Y_list = [], []
    missing = 0
    for session in session_paths:
        fpath = Path(data_root) / session / f"coords_{camera}.json"
        if not fpath.exists():
            missing += 1
            continue
        with open(fpath, encoding="utf-8") as f:
            pairs = json.load(f)
        for pair in pairs:
            door2_pts = {c["number"]: (c["x"], c["y"]) for c in pair["image1_coordinates"]}
            src_pts   = {c["number"]: (c["x"], c["y"]) for c in pair["image2_coordinates"]}
            for num, src_pt in src_pts.items():
                if num in door2_pts:
                    X_list.append(src_pt)
                    Y_list.append(door2_pts[num])
    if missing:
        print(f"  [warn] {missing} сессий без coords_{camera}.json")
    return (
        np.array(X_list, dtype=np.float64),
        np.array(Y_list, dtype=np.float64),
    )


# построители пайплайнов 

def make_poly(degree: int, alpha: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poly",   PolynomialFeatures(degree=degree, include_bias=True)),
        ("ridge",  Ridge(alpha=alpha)),
    ])


def make_krr(alpha: float, gamma: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("krr",    KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)),
    ])


def make_mlp(hidden: tuple, alpha: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp",    MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=alpha,
            learning_rate_init=1e-3,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )),
    ])


# семейства с сетками гиперпараметров

FAMILIES = [
    {
        "name":    "PolyRidge",
        "builder": make_poly,
        "grid":    {"degree": [2, 3], "alpha": [0.01, 0.1, 1.0, 10.0]},
    },
    {
        "name":    "KRR-RBF",
        "builder": make_krr,
        "grid":    {
            "alpha": [0.001, 0.01, 0.1],
            "gamma": [1.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        },
    },
    {
        "name":    "MLP",
        "builder": make_mlp,
        "grid":    {
            "hidden": [(256, 256, 128), (512, 256, 128)],
            "alpha":  [1e-4, 1e-3],
        },
    },
]


# метрика + CV 

def compute_med(model: Pipeline, X: np.ndarray, Y: np.ndarray) -> float:
    Y_pred = model.predict(X)
    return float(np.mean(np.sqrt(np.sum((Y_pred - Y) ** 2, axis=1))))


def cv_med(builder_fn, params: dict, X: np.ndarray, Y: np.ndarray, n_splits: int) -> float:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    meds = []
    for tr, va in kf.split(X):
        m = builder_fn(**params)
        m.fit(X[tr], Y[tr])
        meds.append(compute_med(m, X[va], Y[va]))
    return float(np.mean(meds))


# поиск лучших гиперпараметров 

def grid_search(family: dict, X: np.ndarray, Y: np.ndarray, n_splits: int):
    name, builder, grid = family["name"], family["builder"], family["grid"]
    keys, values = list(grid.keys()), list(grid.values())
    best_med, best_params = np.inf, {}

    col_w = 16
    header = "  " + "".join(f"{k:>{col_w}}" for k in keys) + f"{'cv-MED':>{col_w}}"
    print(f"\n  ── {name} " + "─" * max(0, 50 - len(name)))
    print(header)
    print("  " + "─" * (col_w * (len(keys) + 1)))

    for combo in product(*values):
        params = dict(zip(keys, combo))
        med    = cv_med(builder, params, X, Y, n_splits)
        row    = "  " + "".join(f"{str(v):>{col_w}}" for v in combo) + f"{med:>{col_w}.2f} px"
        marker = "  ◄" if med < best_med else ""
        print(row + marker)
        if med < best_med:
            best_med, best_params = med, params

    param_str = ", ".join(f"{k}={v}" for k, v in best_params.items())
    print(f"\n  ✓ {name} best: cv-MED = {best_med:.2f} px  [{param_str}]")
    return best_params, best_med


# обучение одной камеры

def train_camera(data_root: str, split: dict, camera: str, n_splits: int):
    X_train, Y_train = load_correspondences(data_root, split["train"], camera)
    X_val,   Y_val   = load_correspondences(data_root, split["val"],   camera)

    if len(X_train) == 0:
        print("  [error] нет данных")
        return None, {}

    print(f"  Train: {len(X_train)} точек | Val: {len(X_val)} точек")

    winner_builder, winner_params, winner_med, winner_name = None, {}, np.inf, ""

    for fam in FAMILIES:
        best_p, best_cv = grid_search(fam, X_train, Y_train, n_splits)
        if best_cv < winner_med:
            winner_med, winner_name   = best_cv, fam["name"]
            winner_params, winner_builder = best_p, fam["builder"]

    print(f"\n  {'═'*55}")
    print(f"  Победитель: {winner_name}  {winner_params}")
    print(f"  Финальное обучение на полном train-сплите...")
    final = winner_builder(**winner_params)
    final.fit(X_train, Y_train)

    train_med = compute_med(final, X_train, Y_train)
    val_med   = compute_med(final, X_val,   Y_val)
    print(f"  Train MED : {train_med:.2f} px")
    print(f"  Val   MED : {val_med:.2f} px  ← финальная метрика")

    info = {
        "val_med_px":     round(val_med,   4),
        "train_med_px":   round(train_med, 4),
        "best_model":     winner_name,
        "best_params":    {k: str(v) for k, v in winner_params.items()},
        "cv_med_px":      round(winner_med, 4),
        "n_train_points": int(len(X_train)),
        "n_val_points":   int(len(X_val)),
    }
    return final, info


# main 

def main(data_root: str, split_json: str, n_splits: int) -> None:
    with open(split_json, encoding="utf-8") as f:
        split = json.load(f)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts: dict = {}
    metrics:   dict = {}

    for camera in ("top", "bottom"):
        bar = "=" * 60
        print(f"\n{bar}")
        print(f"  Камера: {camera} → door2")
        print(f"{bar}")
        model, info = train_camera(data_root, split, camera, n_splits)
        if model is not None:
            artifacts[camera] = model
            metrics[f"{camera}_to_door2"] = info

    art_path = ARTIFACTS_DIR / "models.pkl"
    with open(art_path, "wb") as f:
        pickle.dump({"models": artifacts, "img_size": (IMG_W, IMG_H)}, f)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("  ИТОГОВЫЕ МЕТРИКИ (val-сплит):")
    for k, v in metrics.items():
        print(f"    {k:30s}  MED = {v['val_med_px']:.2f} px  [{v['best_model']}]")
    print(f"\n  Артефакты → {art_path}")
    print(f"  Метрики   → {METRICS_PATH}")


# CLI 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Обучение моделей маппинга координат (top/bottom → door2)"
    )
    parser.add_argument("--data_root", default=str(_DEFAULT_ROOT),
                        help=f"Корень датасета (default: {_DEFAULT_ROOT})")
    parser.add_argument("--split",     default=str(_DEFAULT_SPLIT),
                        help=f"Путь к split.json (default: {_DEFAULT_SPLIT})")
    parser.add_argument("--cv_folds",  type=int, default=5,
                        help="Кол-во фолдов CV (default: 5)")
    args = parser.parse_args()
    main(args.data_root, args.split, args.cv_folds)