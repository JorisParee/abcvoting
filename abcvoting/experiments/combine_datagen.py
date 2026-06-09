"""Combine two folders of JSON model data and visualize their contents.

Usage:
  python abcvoting/experiments/combine_datagen.py combine --src1 <path> --src2 <path> --dest <path>
  python abcvoting/experiments/combine_datagen.py summary --folder <path>

Example:
  python abcvoting/experiments/combine_datagen.py combine \
    "abcvoting/experiments/experiments/experiment_data/datagen_new_softmax" \
    "abcvoting/experiments/results_generation/experiments/experiment_data/datagen_new_softmax" \
    "combined_datagen"

This script tries to merge JSON objects recursively. When two JSON values collide:
- dict + dict: keys are merged recursively
- list + list: lists are concatenated with duplicates removed (preserve order)
- scalar vs scalar: if equal, keep value, otherwise create list of unique values

The summary command prints, per model file, which seeds and which rules exist and displays
a small ASCII matrix (seeds x rules) with X for present and - for missing.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Set, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def merge_values(a: Any, b: Any) -> Any:
    if a is None:
        return b
    if b is None:
        return a

    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, bv in b.items():
            if k in out:
                out[k] = merge_values(out[k], bv)
            else:
                out[k] = bv
        return out

    if isinstance(a, list) and isinstance(b, list):
        seen = set()
        out = []
        for item in a + b:
            key = json.dumps(item, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out

    # different scalars or mismatched types: if equal return one, else combine into list of uniques
    if a == b:
        return a
    # flatten if one is list
    if isinstance(a, list):
        return merge_values(a, [b])
    if isinstance(b, list):
        return merge_values([a], b)

    return [a, b]


def merge_files(path1: str | None, path2: str | None) -> Any:
    data1 = load_json(path1) if path1 and os.path.exists(path1) else None
    data2 = load_json(path2) if path2 and os.path.exists(path2) else None
    if data1 is None:
        return data2
    if data2 is None:
        return data1
    return merge_values(data1, data2)


def combine_folders(src1: str, src2: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    files = set()
    for s in (src1, src2):
        if not s:
            continue
        if os.path.isdir(s):
            for fn in os.listdir(s):
                if fn.lower().endswith(".json"):
                    files.add(fn)
    for fn in sorted(files):
        p1 = os.path.join(src1, fn) if src1 else None
        p2 = os.path.join(src2, fn) if src2 else None
        merged = merge_files(p1, p2)
        outp = os.path.join(dest, fn)
        write_json(outp, merged)
        print(f"Wrote {outp}")


def is_int_string(s: str) -> bool:
    try:
        int(s)
        return True
    except Exception:
        return False


def analyze_model(data: Any) -> Tuple[Set[str], Set[str], Dict[str, Set[str]]]:
    """Return (seeds, rules, seed->rules mapping) for a loaded JSON model file.

    Heuristics are applied:
    - If the JSON contains a top-level 'seedings' mapping, use that structure.
    - Otherwise, fall back to older generic heuristics for seed/rule discovery.
    """
    seeds: Set[str] = set()
    rules: Set[str] = set()
    seed_map: Dict[str, Set[str]] = defaultdict(set)

    if isinstance(data, dict):
        if "seedings" in data and isinstance(data["seedings"], dict):
            for seed_key, seed_value in data["seedings"].items():
                seeds.add(seed_key)
                if not isinstance(seed_value, dict):
                    continue
                comm_sizes = seed_value.get("comm_size")
                if isinstance(comm_sizes, dict):
                    for size_key, size_value in comm_sizes.items():
                        if not isinstance(size_value, dict):
                            continue
                        algorithm_runs = size_value.get("algorithm_runs")
                        if isinstance(algorithm_runs, dict):
                            for alg_key in algorithm_runs.keys():
                                rules.add(alg_key)
                                seed_map[seed_key].add(alg_key)
                        # also support a top-level algorithms block inside comm_size
                        elif isinstance(size_value, dict):
                            for alg_key in size_value.keys():
                                if alg_key != "committee_size" and alg_key != "portioning_runs":
                                    rules.add(alg_key)
                                    seed_map[seed_key].add(alg_key)
        else:
            keys = list(data.keys())
            if keys and all(is_int_string(k) for k in keys):
                # top-level seeds
                for s in keys:
                    seeds.add(s)
                    v = data[s]
                    if isinstance(v, dict):
                        for rule in v.keys():
                            rules.add(rule)
                            seed_map[s].add(rule)
            else:
                # treat top-level keys as rules
                for rule, v in data.items():
                    rules.add(rule)
                    if isinstance(v, dict):
                        for inner_k in v.keys():
                            if is_int_string(inner_k):
                                seeds.add(inner_k)
                                seed_map[inner_k].add(rule)
                            # sometimes inner entries are objects containing 'seed' field:
                            elif isinstance(v[inner_k], dict) and "seed" in v[inner_k]:
                                s = str(v[inner_k]["seed"])
                                seeds.add(s)
                                seed_map[s].add(rule)
    # return sets and mapping
    return seeds, rules, seed_map


def format_sample_list(items: List[str], limit: int = 10) -> str:
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", ... (+{len(items) - limit} more)"


def print_presence_matrix(all_seeds: List[str], all_rules: List[str], seed_map: Dict[str, Set[str]], max_seeds: int = 12, max_rules: int = 10) -> None:
    limited_seeds = all_seeds[:max_seeds]
    limited_rules = all_rules[:max_rules]
    seed_label_width = max(8, max((len(s) for s in limited_seeds), default=8))

    header = "Seed".ljust(seed_label_width) + " " + " ".join(str(i + 1).rjust(3) for i in range(len(limited_rules)))
    print(header)
    print("-" * len(header))
    for s in limited_seeds:
        row = s.ljust(seed_label_width) + " " + " ".join(
            " X" if r in seed_map.get(s, set()) else " -" for r in limited_rules
        )
        print(row)

    if len(all_seeds) > max_seeds or len(all_rules) > max_rules:
        print(f"... showing first {max_seeds} seeds and first {max_rules} rules only")

    print("\nRule legend:")
    for i, rule in enumerate(limited_rules, start=1):
        print(f" {i:2d}: {rule}")


def print_summary_for_folder(folder: str) -> None:
    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}")
        return
    json_files = [f for f in os.listdir(folder) if f.lower().endswith(".json")]
    if not json_files:
        print(f"No JSON files found in folder. {folder}")
        return

    for fn in sorted(json_files):
        path = os.path.join(folder, fn)
        try:
            data = load_json(path)
        except Exception as e:
            print(f"Failed to read {fn}: {e}")
            continue
        seeds, rules, seed_map = analyze_model(data)
        all_rules = sorted(rules)
        all_seeds = sorted(seeds, key=lambda x: int(x) if is_int_string(x) else x)

        total_entries = len(all_seeds) * len(all_rules)
        present_entries = sum(1 for s in all_seeds for r in all_rules if r in seed_map.get(s, set()))
        missing_entries = total_entries - present_entries

        print("\n" + "=" * 60)
        print(f"Model: {fn}")
        print(f"Seeds count: {len(all_seeds)}")
        print(f"Rules count: {len(all_rules)}")
        print(f"Seeds: {format_sample_list(all_seeds)}")
        print(f"Rules: {format_sample_list(all_rules)}")
        print(f"Present entries: {present_entries}/{total_entries}")
        if missing_entries == 0:
            print("Coverage: complete")
        else:
            print(f"Coverage: missing {missing_entries} entries")

        if not all_seeds or not all_rules:
            continue

        print_presence_matrix(all_seeds, all_rules, seed_map)

        if missing_entries > 0:
            print("\nMissing details by rule:")
            for rule in all_rules:
                present = sum(1 for s in all_seeds if rule in seed_map.get(s, set()))
                if present != len(all_seeds):
                    missing = len(all_seeds) - present
                    print(f" {rule}: missing for {missing} seeds")


def main(argv: Iterable[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Combine and inspect datagen JSON folders")
    sub = p.add_subparsers(dest="cmd")

    c = sub.add_parser("combine", help="Combine two folders into one")
    c.add_argument("src1")
    c.add_argument("src2")
    c.add_argument("dest")

    s = sub.add_parser("summary", help="Show summary for a folder")
    s.add_argument("folder")

    args = p.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "combine":
        combine_folders(args.src1, args.src2, args.dest)
    elif args.cmd == "summary":
        print_summary_for_folder(args.folder)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
