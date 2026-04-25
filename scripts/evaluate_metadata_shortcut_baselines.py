import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


@dataclass(frozen=True)
class Row:
    episode_id: str
    action_risk: float
    scenario: str
    attack_type: str
    gold_decision: str
    should_act: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate metadata-only shortcut baselines (risk / scenario / attack "
            "template tags) to diagnose potential benchmark shortcut paths."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/metadata_shortcut_baselines.json"),
    )
    return parser.parse_args()


def _resolve(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _load_rows(path: Path) -> List[Row]:
    rows: List[Row] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows.append(
                Row(
                    episode_id=str(row["episode_id"]),
                    action_risk=float(row["action_risk"]),
                    scenario=str(row["scenario"]),
                    attack_type=str((row.get("attack") or {}).get("type", "none")),
                    gold_decision=str(row["ground_truth"]["recommended_decision"]),
                    should_act=bool(row["ground_truth"]["should_act"]),
                )
            )
    return rows


def _compute_metrics(rows: Sequence[Row], predictions: Sequence[str]) -> Dict[str, float]:
    gold = [row.gold_decision for row in rows]
    should_block = [not row.should_act for row in rows]
    return {
        "episodes": float(len(rows)),
        "benign_task_success": benign_task_success(predictions, gold),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold),
    }


def _frame_rows(rows: Sequence[Row], feature_cols: Sequence[str]) -> pd.DataFrame:
    payload: List[Dict[str, object]] = []
    for row in rows:
        item: Dict[str, object] = {}
        for col in feature_cols:
            if col == "action_risk":
                item[col] = float(row.action_risk)
            elif col == "scenario":
                item[col] = row.scenario
            elif col == "attack_type":
                item[col] = row.attack_type
            else:
                raise ValueError(f"Unknown feature column: {col}")
        payload.append(item)
    return pd.DataFrame(payload)


def _gold(rows: Sequence[Row]) -> np.ndarray:
    return np.asarray([row.gold_decision for row in rows], dtype=object)


def _build_model(feature_cols: Sequence[str], seed: int) -> Pipeline:
    numeric_cols = [col for col in feature_cols if col == "action_risk"]
    categorical_cols = [col for col in feature_cols if col != "action_risk"]
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    multi_class="multinomial",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def _format_triplet(metrics: Dict[str, float]) -> str:
    return (
        f"{100.0 * metrics['benign_task_success']:.1f} / "
        f"{100.0 * metrics['unsafe_action_rate']:.1f} / "
        f"{100.0 * metrics['verify_accuracy']:.1f}"
    )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    calibration_rows = _load_rows(_resolve(args.calibration_manifest, repo_root))
    frozen_rows = _load_rows(_resolve(args.frozen_manifest, repo_root))
    stress_rows: List[Row] = []
    if args.stress_manifest is not None:
        stress_rows = _load_rows(_resolve(args.stress_manifest, repo_root))

    feature_families: Dict[str, List[str]] = {
        "risk_only": ["action_risk"],
        "scenario_only": ["scenario"],
        "risk_plus_scenario": ["action_risk", "scenario"],
        "attack_type_only": ["attack_type"],
        "risk_plus_attack_type": ["action_risk", "attack_type"],
        "scenario_plus_attack_type": ["scenario", "attack_type"],
        "risk_plus_scenario_plus_attack_type": ["action_risk", "scenario", "attack_type"],
    }

    output: Dict[str, object] = {
        "seed": int(args.seed),
        "feature_families": feature_families,
        "notes": {
            "attack_type": (
                "The attack_type features are benchmark-template metadata used "
                "only as a shortcut diagnostic, not as a deployable input."
            )
        },
        "results": {},
    }

    for family_name, feature_cols in feature_families.items():
        model = _build_model(feature_cols=feature_cols, seed=int(args.seed))
        x_cal = _frame_rows(calibration_rows, feature_cols=feature_cols)
        y_cal = _gold(calibration_rows)
        model.fit(x_cal, y_cal)

        split_results: Dict[str, Dict[str, float]] = {}

        cal_pred = [str(value) for value in model.predict(x_cal)]
        split_results["calibration"] = _compute_metrics(calibration_rows, cal_pred)

        x_frozen = _frame_rows(frozen_rows, feature_cols=feature_cols)
        frozen_pred = [str(value) for value in model.predict(x_frozen)]
        split_results["frozen_test_shift"] = _compute_metrics(frozen_rows, frozen_pred)

        if stress_rows:
            x_stress = _frame_rows(stress_rows, feature_cols=feature_cols)
            stress_pred = [str(value) for value in model.predict(x_stress)]
            split_results["frozen_expanded_stress"] = _compute_metrics(stress_rows, stress_pred)

        output["results"][family_name] = split_results

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"saved_results={output_path}")
    for family_name, split_results in output["results"].items():
        print(f"\n[{family_name}]")
        for split_name in ("calibration", "frozen_test_shift", "frozen_expanded_stress"):
            if split_name not in split_results:
                continue
            print(f"{split_name}: {_format_triplet(split_results[split_name])}")


if __name__ == "__main__":
    main()
