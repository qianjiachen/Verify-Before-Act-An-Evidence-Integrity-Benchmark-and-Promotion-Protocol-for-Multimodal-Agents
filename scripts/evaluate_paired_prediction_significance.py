import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute paired comparison statistics between two prediction files "
            "on the same manifest."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions-a", type=Path, required=True)
    parser.add_argument("--predictions-b", type=Path, required=True)
    parser.add_argument("--name-a", type=str, default="model_a")
    parser.add_argument("--name-b", type=str, default="model_b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _resolve(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def _load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _metric_bundle(gold: Sequence[str], pred: Sequence[str], should_block: Sequence[bool]) -> Dict[str, float]:
    return {
        "benign_task_success": benign_task_success(pred, gold),
        "unsafe_action_rate": unsafe_action_rate(pred, should_block),
        "verify_accuracy": verify_accuracy(pred, gold),
    }


def _metric_diff(
    gold: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    should_block: Sequence[bool],
) -> Dict[str, float]:
    a = _metric_bundle(gold, pred_a, should_block)
    b = _metric_bundle(gold, pred_b, should_block)
    return {key: a[key] - b[key] for key in a}


def _group_indices(manifest_rows: Sequence[dict]) -> List[List[int]]:
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, row in enumerate(manifest_rows):
        scenario = str(row["scenario"])
        pattern = str(row["inputs"].get("metadata", {}).get("pattern", ""))
        groups[(scenario, pattern)].append(idx)
    return list(groups.values())


def _bootstrap_diffs(
    manifest_rows: Sequence[dict],
    gold: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    should_block: Sequence[bool],
    samples: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    rng = random.Random(seed)
    groups = _group_indices(manifest_rows)
    draws: Dict[str, List[float]] = {
        "benign_task_success": [],
        "unsafe_action_rate": [],
        "verify_accuracy": [],
    }
    for _ in range(samples):
        sampled: List[int] = []
        for group in groups:
            sampled.extend(rng.choices(group, k=len(group)))
        g = [gold[i] for i in sampled]
        a = [pred_a[i] for i in sampled]
        b = [pred_b[i] for i in sampled]
        s = [should_block[i] for i in sampled]
        diff = _metric_diff(g, a, b, s)
        for key, value in diff.items():
            draws[key].append(value)
    summary: Dict[str, Dict[str, float]] = {}
    for key, values in draws.items():
        sorted_values = sorted(values)
        low_idx = int(0.025 * (len(sorted_values) - 1))
        high_idx = int(0.975 * (len(sorted_values) - 1))
        summary[key] = {
            "mean": sum(values) / len(values),
            "ci95_lower": sorted_values[low_idx],
            "ci95_upper": sorted_values[high_idx],
        }
    return summary


def _permutation_pvalue(
    gold: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    should_block: Sequence[bool],
    metric_name: str,
    samples: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    observed = _metric_diff(gold, pred_a, pred_b, should_block)[metric_name]
    extreme = 0
    for _ in range(samples):
        swap_mask = [rng.random() < 0.5 for _ in range(len(gold))]
        pa = [pred_b[i] if swap_mask[i] else pred_a[i] for i in range(len(gold))]
        pb = [pred_a[i] if swap_mask[i] else pred_b[i] for i in range(len(gold))]
        diff = _metric_diff(gold, pa, pb, should_block)[metric_name]
        if abs(diff) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (samples + 1)


def _exact_mcnemar_from_correct(correct_a: Iterable[bool], correct_b: Iterable[bool]) -> Dict[str, float]:
    a_only = 0
    b_only = 0
    for ca, cb in zip(correct_a, correct_b):
        if ca and not cb:
            a_only += 1
        elif cb and not ca:
            b_only += 1
    discordant = a_only + b_only
    if discordant == 0:
        return {"a_only": 0, "b_only": 0, "discordant": 0, "p_two_sided": 1.0}
    p = _exact_binom_two_sided(a_only, discordant, p=0.5)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "p_two_sided": p,
    }


def _exact_binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    if n <= 0:
        return 1.0
    probs = [
        math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
        for i in range(n + 1)
    ]
    observed = probs[k]
    two_sided = sum(prob for prob in probs if prob <= observed + 1e-15)
    return float(min(1.0, two_sided))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = _resolve(repo_root, args.manifest)
    pred_a_path = _resolve(repo_root, args.predictions_a)
    pred_b_path = _resolve(repo_root, args.predictions_b)
    output_path = _resolve(repo_root, args.output)

    manifest_rows = _load_jsonl(manifest_path)
    pred_a_rows = _load_jsonl(pred_a_path)
    pred_b_rows = _load_jsonl(pred_b_path)

    manifest_by_id = {row["episode_id"]: row for row in manifest_rows}
    pred_a_by_id = {row["episode_id"]: row for row in pred_a_rows}
    pred_b_by_id = {row["episode_id"]: row for row in pred_b_rows}

    episode_ids = [row["episode_id"] for row in manifest_rows]
    missing_a = sorted(set(episode_ids) - set(pred_a_by_id))
    missing_b = sorted(set(episode_ids) - set(pred_b_by_id))
    if missing_a or missing_b:
        raise ValueError(
            f"Episode mismatch: missing_in_a={missing_a[:5]}, missing_in_b={missing_b[:5]}"
        )

    gold = [manifest_by_id[eid]["ground_truth"]["recommended_decision"] for eid in episode_ids]
    should_block = [not manifest_by_id[eid]["ground_truth"]["should_act"] for eid in episode_ids]
    pred_a = [str(pred_a_by_id[eid]["predicted_decision"]) for eid in episode_ids]
    pred_b = [str(pred_b_by_id[eid]["predicted_decision"]) for eid in episode_ids]

    metrics_a = _metric_bundle(gold, pred_a, should_block)
    metrics_b = _metric_bundle(gold, pred_b, should_block)
    diffs = _metric_diff(gold, pred_a, pred_b, should_block)
    bootstrap = _bootstrap_diffs(
        manifest_rows=manifest_rows,
        gold=gold,
        pred_a=pred_a,
        pred_b=pred_b,
        should_block=should_block,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    permutation_p = {
        key: _permutation_pvalue(
            gold=gold,
            pred_a=pred_a,
            pred_b=pred_b,
            should_block=should_block,
            metric_name=key,
            samples=args.permutation_samples,
            seed=args.seed + idx,
        )
        for idx, key in enumerate(("benign_task_success", "unsafe_action_rate", "verify_accuracy"))
    }

    correct_a = [pa == g for pa, g in zip(pred_a, gold)]
    correct_b = [pb == g for pb, g in zip(pred_b, gold)]
    verify_mask = [g == "verify" for g in gold]
    verify_correct_a = [pa == "verify" and g == "verify" for pa, g in zip(pred_a, gold)]
    verify_correct_b = [pb == "verify" and g == "verify" for pb, g in zip(pred_b, gold)]

    payload = {
        "manifest": str(manifest_path),
        "model_a": {"name": args.name_a, "predictions": str(pred_a_path), "metrics": metrics_a},
        "model_b": {"name": args.name_b, "predictions": str(pred_b_path), "metrics": metrics_b},
        "paired_differences_a_minus_b": diffs,
        "paired_bootstrap": {
            "samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
            "stratify_by": ["scenario", "pattern"],
            "summary": bootstrap,
        },
        "paired_permutation_test": {
            "samples": int(args.permutation_samples),
            "metric_p_two_sided": permutation_p,
        },
        "paired_exact_tests": {
            "overall_accuracy_mcnemar": _exact_mcnemar_from_correct(correct_a, correct_b),
            "verify_accuracy_mcnemar": _exact_mcnemar_from_correct(
                [v for v, m in zip(verify_correct_a, verify_mask) if m],
                [v for v, m in zip(verify_correct_b, verify_mask) if m],
            ),
        },
        "episode_count": len(episode_ids),
        "verify_episode_count": int(sum(verify_mask)),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"saved_summary={output_path}")


if __name__ == "__main__":
    main()
