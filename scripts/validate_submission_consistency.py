import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate submission-facing consistency across manuscript claims, "
            "artifact metrics, and referenced path existence."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/submission_consistency_check_latest.json"),
        help="Output JSON path for the validation report.",
    )
    return parser.parse_args()


def _resolve(repo_root: Path, p: Path) -> Path:
    return p if p.is_absolute() else repo_root / p


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x: float) -> float:
    return round(100.0 * float(x), 1)


def _extract_backtick_paths(md_text: str) -> List[str]:
    raw = re.findall(r"`([^`\n]+)`", md_text)
    candidates: List[str] = []
    for token in raw:
        cleaned = token.strip().strip(".,;:()[]{}")
        if not cleaned:
            continue
        if cleaned.startswith(("http://", "https://")):
            continue
        if " " in cleaned:
            continue
        if "/" not in cleaned:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_\-./*<>]+", cleaned):
            continue
        candidates.append(cleaned)
    return sorted(set(candidates))


def _exists_with_wildcard(repo_root: Path, relative: str) -> Tuple[bool, str]:
    if "*" in relative:
        matched = list(repo_root.glob(relative))
        return (len(matched) > 0, f"glob_match_count={len(matched)}")
    path = repo_root / relative
    return (path.exists(), "exists" if path.exists() else "missing")


def _format_sci_literal(value: float) -> str:
    return f"p={float(value):.1e}"


def _check_manuscript_literals(
    main_tex: str,
    triplets: Dict[str, Tuple[float, float, float]],
    paired: dict,
) -> Dict[str, object]:
    failures: List[str] = []
    checks: Dict[str, bool] = {}
    for name, (a, b, c) in triplets.items():
        literal = f"{a:.1f}\\ /\\ {b:.1f}\\ /\\ {c:.1f}"
        ok = literal in main_tex
        checks[name] = ok
        if not ok:
            failures.append(f"missing_literal:{name}:{literal}")

    paired_literals = [
        _format_sci_literal(
            paired["paired_permutation_test"]["metric_p_two_sided"]["benign_task_success"]
        ),
        _format_sci_literal(
            paired["paired_permutation_test"]["metric_p_two_sided"]["verify_accuracy"]
        ),
        _format_sci_literal(
            paired["paired_exact_tests"]["overall_accuracy_mcnemar"]["p_two_sided"]
        ),
        _format_sci_literal(
            paired["paired_exact_tests"]["verify_accuracy_mcnemar"]["p_two_sided"]
        ),
        "{[}+15.6,\\ +32.3{]}",
        "{[}+65.6,\\ +90.6{]}",
    ]
    for lit in paired_literals:
        ok = lit in main_tex
        checks[f"paired:{lit}"] = ok
        if not ok:
            failures.append(f"missing_literal:paired:{lit}")

    return {"checks": checks, "failures": failures}


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    main_tex_path = repo_root / "paper/latex/main.tex"
    checklist_path = repo_root / "paper/submission_final_checklist.md"
    rebuttal_map_path = repo_root / "paper/rebuttal_evidence_map.md"

    promoted_frozen = _load_json(
        repo_root / "outputs/repro/frozen_promoted_bootstrap.json"
    )["overall"]["point_metrics"]
    promoted_stress = _load_json(
        repo_root / "outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json"
    )["overall"]["point_metrics"]
    direct_frozen = _load_json(
        repo_root / "outputs/reviewer_followup/direct_multimodal_llm_test_shift_summary.json"
    )["result"]["metrics"]
    paired = _load_json(
        repo_root
        / "outputs/reviewer_followup/paired_significance_promoted_vs_direct_multimodal_test_shift.json"
    )

    expected_triplets = {
        "promoted_frozen": (
            _pct(promoted_frozen["benign_task_success"]),
            _pct(promoted_frozen["unsafe_action_rate"]),
            _pct(promoted_frozen["verify_accuracy"]),
        ),
        "promoted_stress": (
            _pct(promoted_stress["benign_task_success"]),
            _pct(promoted_stress["unsafe_action_rate"]),
            _pct(promoted_stress["verify_accuracy"]),
        ),
        "direct_frozen": (
            _pct(direct_frozen["benign_task_success"]),
            _pct(direct_frozen["unsafe_action_rate"]),
            _pct(direct_frozen["verify_accuracy"]),
        ),
    }

    main_tex = main_tex_path.read_text(encoding="utf-8")
    manuscript_check = _check_manuscript_literals(
        main_tex=main_tex,
        triplets=expected_triplets,
        paired=paired,
    )

    checklist_paths = _extract_backtick_paths(checklist_path.read_text(encoding="utf-8"))
    rebuttal_paths = _extract_backtick_paths(rebuttal_map_path.read_text(encoding="utf-8"))
    referenced_paths = sorted(set(checklist_paths + rebuttal_paths))

    path_results: Dict[str, Dict[str, object]] = {}
    path_failures: List[str] = []
    for rel in referenced_paths:
        ok, note = _exists_with_wildcard(repo_root, rel)
        path_results[rel] = {"ok": ok, "note": note}
        if not ok:
            path_failures.append(f"missing_path:{rel}")

    paired_snapshot = {
        "bts_diff_points": round(100.0 * paired["paired_differences_a_minus_b"]["benign_task_success"], 2),
        "verify_diff_points": round(100.0 * paired["paired_differences_a_minus_b"]["verify_accuracy"], 2),
        "bts_perm_p": paired["paired_permutation_test"]["metric_p_two_sided"]["benign_task_success"],
        "verify_perm_p": paired["paired_permutation_test"]["metric_p_two_sided"]["verify_accuracy"],
    }

    failures = manuscript_check["failures"] + path_failures
    report = {
        "status": "pass" if not failures else "fail",
        "expected_triplets_percent": expected_triplets,
        "paired_significance_snapshot": paired_snapshot,
        "manuscript_literal_check": manuscript_check,
        "path_existence_check": {
            "checked_files": [str(checklist_path), str(rebuttal_map_path)],
            "count": len(path_results),
            "results": path_results,
            "failures": path_failures,
        },
        "failures": failures,
    }

    output_path = _resolve(repo_root, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved_report={output_path}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
