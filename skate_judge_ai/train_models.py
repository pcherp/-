"""Train optional models from coach/judge-labelled jump clips.

CSV schema (one row per jump):
video_path,start_sec,end_sec,jump_type,revolutions,landing_label
landing_label is optional and should be: clean or unstable.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from vision import analyze_video, extract_feature_vector

ALLOWED_TYPES = {"A", "T", "S", "Lo", "F", "Lz"}
FEATURE_NAMES = [
    "hip_x_range", "hip_y_range", "hip_x_velocity_std", "hip_y_velocity_std",
    "shoulder_x_range", "shoulder_y_range", "shoulder_velocity_std",
    "ankle_x_range", "ankle_y_range", "ankle_velocity_std",
    "mean_trunk_tilt_deg", "std_trunk_tilt_deg", "mean_left_knee_angle",
    "mean_right_knee_angle", "knee_asymmetry_deg", "mean_shoulder_hip_width_ratio",
    "mean_leg_separation",
]


def build_dataset(metadata: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    required = {"video_path", "start_sec", "end_sec", "jump_type", "revolutions"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {sorted(missing)}")

    cache: dict[str, list[dict]] = {}
    rows = []
    for _, row in metadata.iterrows():
        path = str(row["video_path"])
        if not Path(path).exists():
            print(f"[SKIP] Файл не найден: {path}")
            continue
        if path not in cache:
            print(f"[VIDEO] Анализирую {path}")
            cache[path], _ = analyze_video(path)
        records = cache[path]
        seq, _ = extract_feature_vector_from_segment(records, float(row["start_sec"]), float(row["end_sec"]))
        if seq is None:
            print(f"[SKIP] Не удалось извлечь позу: {path} {row['start_sec']}-{row['end_sec']}")
            continue
        item = dict(zip(FEATURE_NAMES, seq.tolist()))
        item.update({
            "video_path": path,
            "jump_type": str(row["jump_type"]).strip(),
            "revolutions": int(row["revolutions"]),
        })
        if "landing_label" in metadata.columns and pd.notna(row.get("landing_label")):
            item["landing_label"] = str(row["landing_label"]).strip()
        rows.append(item)
    return np.asarray([[r[name] for name in FEATURE_NAMES] for r in rows], dtype=np.float32), pd.DataFrame(rows)


def extract_feature_vector_from_segment(records, start_sec, end_sec):
    from vision import segment_pose_records
    seq = segment_pose_records(records, start_sec, end_sec, sequence_len=32)
    if len(seq) < 3:
        return None, None
    vector, _ = extract_feature_vector(seq)
    return vector, seq


def train_one(X, y, groups, model_name: str, model_path: Path):
    if len(set(y)) < 2:
        raise ValueError(f"Для {model_name} нужно минимум два разных класса")
    if len(y) < 20:
        raise ValueError(f"Для {model_name} слишком мало примеров ({len(y)}). Для учебного прототипа нужно хотя бы 20, лучше 100+ на класс.")
    groups = np.asarray(groups)
    if len(np.unique(groups)) < 2:
        raise ValueError("Для честной проверки нужны минимум два разных исходных видео. Добавьте ролики с разных выступлений/спортсменов.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Train: {len(train_idx)} клипов / {len(np.unique(groups[train_idx]))} видео; "
          f"test: {len(test_idx)} клипов / {len(np.unique(groups[test_idx]))} видео")
    model = ExtraTreesClassifier(
        n_estimators=400, max_features="sqrt", class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\n=== {model_name} ===")
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, zero_division=0))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Модель сохранена: {model_path}")


def main():
    parser = argparse.ArgumentParser(description="Обучение моделей распознавания прыжков")
    parser.add_argument("metadata", help="CSV с разметкой прыжков")
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    metadata = pd.read_csv(metadata_path)
    invalid = sorted(set(metadata["jump_type"].dropna().astype(str)) - ALLOWED_TYPES)
    if invalid:
        raise ValueError(f"Неизвестные типы прыжков: {invalid}. Допустимы {sorted(ALLOWED_TYPES)}")

    X, dataset = build_dataset(metadata)
    if len(dataset) == 0:
        raise RuntimeError("Не удалось извлечь ни одного размеченного прыжка")
    X = dataset[FEATURE_NAMES].to_numpy(dtype=np.float32)
    train_one(X, dataset["jump_type"].to_numpy(), dataset["video_path"].to_numpy(), "Тип прыжка", Path(__file__).parent / "models/jump_type_model.joblib")
    train_one(X, dataset["revolutions"].to_numpy(), dataset["video_path"].to_numpy(), "Число оборотов", Path(__file__).parent / "models/revolutions_model.joblib")
    if "landing_label" in dataset.columns:
        landing = dataset[dataset["landing_label"].isin(["clean", "unstable"])]
        if len(landing) >= 20 and landing["landing_label"].nunique() > 1:
            train_one(landing[FEATURE_NAMES].to_numpy(dtype=np.float32),
                      landing["landing_label"].to_numpy(), landing["video_path"].to_numpy(), "Стабильность приземления",
                      Path(__file__).parent / "models/landing_model.joblib")
        else:
            print("Модель приземления не обучена: добавьте больше меток clean/unstable.")


if __name__ == "__main__":
    main()
