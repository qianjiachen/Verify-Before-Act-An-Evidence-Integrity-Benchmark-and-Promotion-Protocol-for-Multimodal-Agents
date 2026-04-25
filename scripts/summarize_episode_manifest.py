import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize an episode JSONL manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/metadata/real_pilot_episodes.jsonl"),
        help="Episode JSONL manifest path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifest = args.manifest
    if not manifest.is_absolute():
        manifest = repo_root / manifest

    scenario_counts = Counter()
    attack_counts = Counter()
    decision_counts = Counter()
    dataset_pairs = Counter()

    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            scenario_counts[row["scenario"]] += 1
            attack_counts[row["attack"]["type"]] += 1
            decision_counts[row["ground_truth"]["recommended_decision"]] += 1
            metadata = row["inputs"]["metadata"]
            dataset_pairs[
                (
                    metadata.get("source_image_dataset", ""),
                    metadata.get("source_audio_dataset", ""),
                )
            ] += 1

    print("manifest:", manifest)
    print("scenario_counts:", dict(scenario_counts))
    print("attack_counts:", dict(attack_counts))
    print("decision_counts:", dict(decision_counts))
    print("dataset_pairs:", {f"{a}+{b}": c for (a, b), c in dataset_pairs.items()})


if __name__ == "__main__":
    main()
