import argparse
import random
import tarfile
from pathlib import Path
from typing import Dict, List, Set, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a pilot subset from one ASVspoof 2021 DF tar archive.")
    parser.add_argument("--archive", type=Path, required=True, help="Path to one DF part archive.")
    parser.add_argument("--protocol", type=Path, required=True, help="Path to trial_metadata.txt.")
    parser.add_argument(
        "--exclude-protocol",
        type=Path,
        action="append",
        default=[],
        help="Optional protocol file whose file ids should be excluded from sampling. Repeat as needed.",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Directory for extracted subset audio.")
    parser.add_argument("--samples-per-label", type=int, default=32, help="Number of bona_fide and spoof files.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    return parser.parse_args()


def read_protocol(protocol_path: Path) -> Dict[str, Tuple[str, List[str]]]:
    protocol: Dict[str, Tuple[str, List[str]]] = {}
    with protocol_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) < 6:
                continue
            file_id = tokens[1]
            label = None
            for token in tokens:
                lowered = token.lower()
                if lowered in {"bonafide", "bona_fide"}:
                    label = "bona_fide"
                elif lowered == "spoof":
                    label = "spoof"
            if label is not None:
                protocol[file_id] = (label, tokens)
    return protocol


def list_archive_members(archive_path: Path) -> Tuple[Set[str], Dict[str, tarfile.TarInfo]]:
    available_ids: Set[str] = set()
    member_index: Dict[str, tarfile.TarInfo] = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = Path(member.name).name
            stem = Path(name).stem
            if stem.startswith("DF_E_"):
                available_ids.add(stem)
                member_index[stem] = member
    return available_ids, member_index


def choose_ids(
    protocol: Dict[str, Tuple[str, List[str]]],
    available_ids: Set[str],
    excluded_ids: Set[str],
    samples_per_label: int,
    seed: int,
) -> Dict[str, List[str]]:
    buckets = {"bona_fide": [], "spoof": []}
    for file_id, (label, _) in protocol.items():
        if file_id in available_ids and file_id not in excluded_ids:
            buckets[label].append(file_id)

    rng = random.Random(seed)
    chosen: Dict[str, List[str]] = {}
    for label, items in buckets.items():
        items = sorted(items)
        if len(items) <= samples_per_label:
            chosen[label] = items
        else:
            chosen[label] = sorted(rng.sample(items, samples_per_label))
    return chosen


def extract_selected(
    archive_path: Path,
    member_index: Dict[str, tarfile.TarInfo],
    selected_ids: Set[str],
    output_root: Path,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for file_id in sorted(selected_ids):
            member = member_index[file_id]
            target = output_root / Path(member.name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("wb") as dst:
                if src is None:
                    continue
                dst.write(src.read())


def main() -> None:
    args = parse_args()
    archive_path = args.archive.resolve()
    protocol_path = args.protocol.resolve()
    output_root = args.output_root.resolve()

    protocol = read_protocol(protocol_path)
    excluded_ids: Set[str] = set()
    for extra_protocol_path in args.exclude_protocol:
        extra_protocol = read_protocol(extra_protocol_path.resolve())
        excluded_ids.update(extra_protocol.keys())
    available_ids, member_index = list_archive_members(archive_path)
    chosen = choose_ids(protocol, available_ids, excluded_ids, args.samples_per_label, args.seed)
    selected_ids = set(chosen["bona_fide"] + chosen["spoof"])

    extract_selected(archive_path, member_index, selected_ids, output_root)

    subset_protocol = output_root / "trial_metadata_subset.txt"
    with subset_protocol.open("w", encoding="utf-8") as handle:
        for file_id in sorted(selected_ids):
            _, tokens = protocol[file_id]
            handle.write(" ".join(tokens) + "\n")

    print(f"available_ids={len(available_ids)}")
    print(f"excluded_ids={len(excluded_ids)}")
    print(f"selected_bona_fide={len(chosen['bona_fide'])}")
    print(f"selected_spoof={len(chosen['spoof'])}")
    print(f"saved_audio_dir={output_root}")
    print(f"saved_protocol={subset_protocol}")


if __name__ == "__main__":
    main()
