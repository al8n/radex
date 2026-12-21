#!/usr/bin/env python3
"""Compare Criterion ABBA benchmark results, render baselines, and merge OS matrices.

Run by `.github/workflows/benchmark.yml` after `ci/ab_bench.sh` (for same-runner
alternating ABBA comparisons or head-only baselines) and by `matrix-dispatch` /
`matrix-summary` (for cross-OS / cross-arch summary tables).

`--selftest` verifies pairing by `full_id`, multi-round aggregation, head-only
baselines, matrix merging, and all refusal paths on synthetic Criterion trees.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

BASE = "base"
HEAD = "head"

# Past this change either way a row is counted in the summary line.
NOTABLE = 0.05


def die(message: str) -> None:
    print(f"\n**Benchmark comparison failed:** {message}\n", file=sys.stderr)
    sys.exit(1)


def parse_positive_ns(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        die(f"non-numeric median `{value!r}` in {context}")
    ns = float(value)
    if not math.isfinite(ns) or ns <= 0:
        die(f"non-positive or non-finite median `{value!r}` in {context}")
    return ns


def load_baseline(criterion_home: str, baseline: str) -> dict[str, float]:
    """`{validated full_id: median ns}` saved under `baseline`."""
    out: dict[str, float] = {}
    for dirpath, _dirnames, filenames in os.walk(criterion_home):
        if os.path.basename(dirpath) != baseline or "estimates.json" not in filenames:
            continue
        estimates = os.path.join(dirpath, "estimates.json")
        try:
            with open(estimates, encoding="utf-8") as handle:
                raw_median = json.load(handle)["median"]["point_estimate"]
        except (OSError, ValueError, KeyError, TypeError) as err:
            die(f"cannot read the median in `{estimates}`: {err}")
        median = parse_positive_ns(raw_median, f"`{estimates}`")

        bench_meta = os.path.join(dirpath, "benchmark.json")
        try:
            with open(bench_meta, encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, ValueError) as err:
            die(f"cannot read benchmark metadata `{bench_meta}`: {err}")
        full_id = meta.get("full_id") if isinstance(meta, dict) else None
        if not isinstance(full_id, str) or not full_id.strip():
            die(f"missing or empty `full_id` in `{bench_meta}`")
        if full_id in out:
            die(f"duplicate benchmark `full_id` `{full_id}` under baseline `{baseline}`")
        out[full_id] = median
    return out


def load_rounds(
    criterion_home: str, side: str, rounds: int
) -> dict[str, list[float]]:
    """Load `{full_id: [round_1_ns, ..., round_R_ns]}` requiring every round."""
    per_round: list[dict[str, float]] = []
    for r in range(1, rounds + 1):
        label = f"{side}_r{r}"
        data = load_baseline(criterion_home, label)
        if not data:
            die(
                f"no `{label}` results under `{criterion_home}`: "
                f"{side} round {r}/{rounds} did not run"
            )
        per_round.append(data)

    first_ids = set(per_round[0])
    for idx, data in enumerate(per_round[1:], start=2):
        ids = set(data)
        if ids != first_ids:
            missing = sorted(first_ids - ids)
            extra = sorted(ids - first_ids)
            die(
                f"{side} round {idx} benchmark set drifted from round 1 "
                f"(missing={missing}, extra={extra})"
            )

    return {
        full_id: [data[full_id] for data in per_round]
        for full_id in sorted(first_ids)
    }


def duration(ns: float) -> str:
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.3g} {unit}"
    return f"{ns:.3g} ns"


def report_ab(
    criterion_home: str, base_rev: str, head_rev: str, host: str, rounds: int
) -> str:
    base = load_rounds(criterion_home, BASE, rounds)
    head = load_rounds(criterion_home, HEAD, rounds)

    common = sorted(set(base) & set(head))
    if not common:
        die("the two sides measured no benchmark in common, so there is nothing to compare")

    rows = []
    for name in common:
        base_vals = base[name]
        head_vals = head[name]
        base_med = statistics.median(base_vals)
        head_med = statistics.median(head_vals)
        ratio = head_med / base_med
        round_ratios = [h / b for b, h in zip(base_vals, head_vals)]
        rows.append((ratio, name, base_med, head_med, round_ratios))
    rows.sort(key=lambda row: (-row[0], row[1]))

    ratios = [row[0] for row in rows]
    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    slower = sum(1 for r in ratios if r > 1 + NOTABLE)
    faster = sum(1 for r in ratios if r < 1 - NOTABLE)

    schedule = " ".join("AB" if r % 2 == 1 else "BA" for r in range(1, rounds + 1))
    lines = ["## Benchmarks: head against base (same-runner ABBA)", ""]
    lines.append(f"- base `{base_rev}`, head `{head_rev}`")
    if base_rev == head_rev:
        lines.append(
            "- base and head are the same commit, so every change below is this "
            "runner's noise floor"
        )
    lines.append(f"- host: {host}")
    lines.append(f"- schedule: {rounds} round(s) (`{schedule}`), Criterion `--quick` medians")
    lines.append(
        f"- {len(rows)} benchmarks; geometric mean head/base {geomean:.3f}; "
        f"{slower} slower and {faster} faster by more than {NOTABLE:.0%}"
    )
    lines.append("- informational: shared-runner medians with no pass/fail threshold")
    for label, ids in (
        ("only the base measured", sorted(set(base) - set(head))),
        ("only the head measured", sorted(set(head) - set(base))),
    ):
        if ids:
            names = ", ".join(f"`{name}`" for name in ids)
            lines.append(f"- {label}: {names}")

    if rounds > 1:
        lines += [
            "",
            "| benchmark | base | head | head/base | change | per-round ratios |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for ratio, name, base_ns, head_ns, round_ratios in rows:
            rr = ", ".join(f"{r:.3f}" for r in round_ratios)
            lines.append(
                f"| `{name}` | {duration(base_ns)} | {duration(head_ns)} | "
                f"{ratio:.3f} | {ratio - 1:+.1%} | {rr} |"
            )
    else:
        lines += [
            "",
            "| benchmark | base | head | head/base | change |",
            "|---|---:|---:|---:|---:|",
        ]
        for ratio, name, base_ns, head_ns, _ in rows:
            lines.append(
                f"| `{name}` | {duration(base_ns)} | {duration(head_ns)} | "
                f"{ratio:.3f} | {ratio - 1:+.1%} |"
            )
    return "\n".join(lines) + "\n"


def report_head_only(
    criterion_home: str, base_rev: str, head_rev: str, host: str, rounds: int
) -> str:
    head = load_rounds(criterion_home, HEAD, rounds)

    rows = []
    for name in sorted(head):
        vals = head[name]
        rows.append((name, statistics.median(vals), min(vals), max(vals)))

    lines = ["## Benchmarks: head-only baseline", ""]
    lines.append(
        f"- base `{base_rev}` lacks `radex_bench`, so this run records a `head` (`{head_rev}`) baseline"
    )
    lines.append(f"- host: {host}")
    lines.append(f"- {len(rows)} benchmarks across {rounds} round(s), Criterion `--quick` medians")

    if rounds > 1:
        lines += [
            "",
            "| benchmark | head (median) | min..max |",
            "|---|---:|---:|",
        ]
        for name, med, lo, hi in rows:
            lines.append(f"| `{name}` | {duration(med)} | {duration(lo)} .. {duration(hi)} |")
    else:
        lines += [
            "",
            "| benchmark | head |",
            "|---|---:|",
        ]
        for name, med, _, _ in rows:
            lines.append(f"| `{name}` | {duration(med)} |")
    return "\n".join(lines) + "\n"


def export_json(
    criterion_home: str, baseline: str, label: str, host: str, rev: str, out_path: str
) -> None:
    if not label.strip():
        die("`--label` must be non-empty")
    if not rev.strip():
        die("`--head-rev` must be non-empty")
    data = load_baseline(criterion_home, baseline)
    if not data:
        die(f"no `{baseline}` results under `{criterion_home}` to export")
    benchmarks = {name: ns for name, ns in sorted(data.items())}
    payload = {
        "label": label,
        "host": host,
        "rev": rev,
        "benchmarks": benchmarks,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def merge_matrix(
    paths: list[str],
    expected_labels: list[str] | None = None,
    allow_partial: bool = False,
) -> str:
    if not paths:
        die("no matrix summary JSON files provided")

    legs: list[dict] = []
    seen_labels: set[str] = set()
    revs: set[str] = set()

    for path in paths:
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as err:
            die(f"cannot read matrix JSON `{path}`: {err}")
        if not isinstance(payload, dict):
            die(f"malformed matrix JSON `{path}`: root must be an object")

        label = payload.get("label")
        host = payload.get("host")
        rev = payload.get("rev")
        benches = payload.get("benchmarks")

        if not isinstance(label, str) or not label.strip():
            die(f"malformed matrix JSON `{path}`: missing or empty `label`")
        if label in seen_labels:
            die(f"duplicate runner label `{label}` across matrix JSON files")
        seen_labels.add(label)

        if not isinstance(host, str) or not host.strip():
            die(f"malformed matrix JSON `{path}`: missing or empty `host`")
        if not isinstance(rev, str) or not rev.strip():
            die(f"malformed matrix JSON `{path}`: missing or empty `rev`")
        revs.add(rev)

        if not isinstance(benches, dict) or not benches:
            die(f"malformed matrix JSON `{path}`: `benchmarks` must be a non-empty object")

        validated_benches: dict[str, float] = {}
        for bench_name, raw_val in benches.items():
            if not isinstance(bench_name, str) or not bench_name.strip():
                die(f"malformed benchmark name `{bench_name!r}` in `{path}`")
            validated_benches[bench_name] = parse_positive_ns(
                raw_val, f"`{path}` benchmark `{bench_name}`"
            )

        legs.append(
            {
                "label": label,
                "host": host,
                "rev": rev,
                "benchmarks": validated_benches,
            }
        )

    if len(revs) > 1:
        die(f"matrix JSON files come from different revisions: {sorted(revs)}")

    missing_labels: list[str] = []
    if expected_labels:
        expected_set = set(expected_labels)
        extra_labels = sorted(seen_labels - expected_set)
        if extra_labels:
            die(f"unexpected runner label(s) in matrix JSON: {extra_labels}")
        missing_labels = sorted(expected_set - seen_labels)
        if missing_labels and not allow_partial:
            die(f"missing expected matrix summary label(s): {missing_labels}")

    legs.sort(key=lambda item: item["label"])
    all_benches = sorted({name for leg in legs for name in leg["benchmarks"]})
    if not all_benches:
        die("merged matrix has zero benchmarks")

    lines = ["## Cross-OS / Cross-Arch Benchmark Matrix", ""]
    lines.append(f"- revision: `{next(iter(revs))}`")
    if missing_labels:
        lines.append(
            "- **partial results** — missing leg(s): "
            + ", ".join(f"`{lbl}`" for lbl in missing_labels)
        )
    for leg in legs:
        lines.append(
            f"- **{leg['label']}**: host `{leg['host']}`, "
            f"{len(leg['benchmarks'])} benchmarks"
        )
    lines.append("")
    header = "| benchmark | " + " | ".join(leg["label"] for leg in legs) + " |"
    sep = "|---|" + "|".join("---:" for _ in legs) + "|"
    lines.extend([header, sep])
    for bench in all_benches:
        cells = [f"`{bench}`"]
        for leg in legs:
            val = leg["benchmarks"].get(bench)
            cells.append(duration(val) if val is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def selftest() -> int:
    """Run all report modes and required refusal paths on synthetic Criterion trees."""
    import shutil
    import subprocess
    import tempfile

    def make_tree(
        entries: list[tuple[str, str, str, float]],
        broken_estimates: tuple[str, str] | None = None,
        omit_bench_json: tuple[str, str] | None = None,
    ) -> str:
        """entries: list of `(baseline, rel_dir, full_id, median_ns)`."""
        root = tempfile.mkdtemp(prefix="ab-compare-selftest-")
        for baseline, rel_dir, full_id, ns in entries:
            path = os.path.join(root, *rel_dir.split("/"), baseline)
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "estimates.json"), "w", encoding="utf-8") as handle:
                if broken_estimates == (baseline, rel_dir):
                    handle.write("{")
                else:
                    json.dump({"median": {"point_estimate": ns}}, handle)
            if omit_bench_json != (baseline, rel_dir):
                with open(os.path.join(path, "benchmark.json"), "w", encoding="utf-8") as handle:
                    json.dump({"full_id": full_id}, handle)
        return root

    def run_cli(extra_args: list[str]) -> tuple[int, str]:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), *extra_args],
            capture_output=True,
            text=True,
        )
        return proc.returncode, proc.stdout + proc.stderr

    failures: list[str] = []

    def expect(label: str, ok: bool, output: str) -> None:
        print(f"  {'ok' if ok else 'FAILED'}: {label}")
        if not ok:
            failures.append(label)
            print("    " + output.replace("\n", "\n    "))

    roots: list[str] = []
    try:
        # 1. Two-round ABBA paired run.
        root = make_tree(
            [
                ("base_r1", "g/a", "g/a", 100.0),
                ("base_r1", "g/b", "g/b", 100.0),
                ("base_r1", "g/gone", "g/gone", 50.0),
                ("base_r2", "g/a", "g/a", 100.0),
                ("base_r2", "g/b", "g/b", 100.0),
                ("base_r2", "g/gone", "g/gone", 50.0),
                ("head_r1", "g/a", "g/a", 112.0),
                ("head_r1", "g/b", "g/b", 82.0),
                ("head_r1", "g/new", "g/new", 70.0),
                ("head_r2", "g/a", "g/a", 108.0),
                ("head_r2", "g/b", "g/b", 78.0),
                ("head_r2", "g/new", "g/new", 70.0),
            ]
        )
        roots.append(root)
        code, out = run_cli(
            [
                "--criterion-home",
                root,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "2",
                "--host",
                "selftest",
            ]
        )
        expect("paired ABBA run exits 0", code == 0, out)
        expect("slowdown sorts before speedup", out.find("`g/a`") < out.find("`g/b`"), out)
        expect(
            "medians across rounds compute exact +10.0% and -20.0%",
            "+10.0%" in out and "-20.0%" in out,
            out,
        )
        expect("unpaired rows are named", "`g/gone`" in out and "`g/new`" in out, out)
        expect("summary counts slower and faster", "1 slower and 1 faster" in out, out)
        expect("AB BA schedule noted", "`AB BA`" in out, out)
        expect("different commits not called noise floor", "noise floor" not in out, out)

        # 2. Same commit calls out noise floor.
        code, out = run_cli(
            [
                "--criterion-home",
                root,
                "--base-rev",
                "h" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "2",
                "--host",
                "selftest",
            ]
        )
        expect("same commit reports noise floor", code == 0 and "noise floor" in out, out)

        # 3. Missing round fails loudly.
        root_missing_r2 = make_tree(
            [
                ("base_r1", "g/a", "g/a", 100.0),
                ("base_r2", "g/a", "g/a", 100.0),
                ("head_r1", "g/a", "g/a", 100.0),
            ]
        )
        roots.append(root_missing_r2)
        code, out = run_cli(
            [
                "--criterion-home",
                root_missing_r2,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "2",
            ]
        )
        expect("missing round 2 fails", code == 1 and "head_r2" in out, out)

        # 4. Sanitized directory collision with distinct full_id must NOT pair.
        root_collision = make_tree(
            [
                ("base_r1", "g/a_b", "g/a:b", 100.0),
                ("head_r1", "g/a_b", "g/a_b", 400.0),
            ]
        )
        roots.append(root_collision)
        code, out = run_cli(
            [
                "--criterion-home",
                root_collision,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "1",
            ]
        )
        expect(
            "sanitized directory collision with distinct full_id is refused",
            code == 1 and "nothing to compare" in out,
            out,
        )

        # 5. Duplicate full_id in one baseline fails loudly.
        root_dup_id = make_tree(
            [
                ("base_r1", "g/dir1", "g/same", 100.0),
                ("base_r1", "g/dir2", "g/same", 120.0),
                ("head_r1", "g/dir1", "g/same", 100.0),
            ]
        )
        roots.append(root_dup_id)
        code, out = run_cli(
            [
                "--criterion-home",
                root_dup_id,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "1",
            ]
        )
        expect("duplicate full_id fails", code == 1 and "duplicate benchmark" in out, out)

        # 6. Missing benchmark.json fails loudly.
        root_no_meta = make_tree(
            [
                ("base_r1", "g/a", "g/a", 100.0),
                ("head_r1", "g/a", "g/a", 100.0),
            ],
            omit_bench_json=("head_r1", "g/a"),
        )
        roots.append(root_no_meta)
        code, out = run_cli(
            [
                "--criterion-home",
                root_no_meta,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "1",
            ]
        )
        expect("missing benchmark.json fails", code == 1 and "benchmark metadata" in out, out)

        # 7. Malformed estimates.json fails loudly.
        root_broken = make_tree(
            [
                ("base_r1", "g/a", "g/a", 100.0),
                ("head_r1", "g/a", "g/a", 100.0),
            ],
            broken_estimates=("head_r1", "g/a"),
        )
        roots.append(root_broken)
        code, out = run_cli(
            [
                "--criterion-home",
                root_broken,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "1",
            ]
        )
        expect("unreadable estimate fails", code == 1 and "cannot read" in out, out)

        # 8. Head-only baseline mode succeeds cleanly.
        root_head_only = make_tree(
            [
                ("head_r1", "g/a", "g/a", 100.0),
                ("head_r1", "g/b", "g/b", 2500.0),
                ("head_r2", "g/a", "g/a", 110.0),
                ("head_r2", "g/b", "g/b", 2700.0),
            ]
        )
        roots.append(root_head_only)
        code, out = run_cli(
            [
                "--criterion-home",
                root_head_only,
                "--base-rev",
                "b" * 7,
                "--head-rev",
                "h" * 7,
                "--rounds",
                "2",
                "--mode",
                "head-only",
                "--host",
                "selftest",
            ]
        )
        expect(
            "head-only baseline succeeds with median and range",
            code == 0 and "head-only baseline" in out and "`g/a`" in out and "105 ns" in out,
            out,
        )

        # 9. Export JSON and merge-matrix with strict validation.
        export_dir = tempfile.mkdtemp(prefix="ab-compare-matrix-")
        roots.append(export_dir)
        tree_linux = make_tree(
            [("head", "g/a", "g/a", 120.0), ("head", "g/b", "g/b", 4000.0)]
        )
        tree_macos = make_tree(
            [("head", "g/a", "g/a", 95.0), ("head", "g/b", "g/b", 3100.0)]
        )
        roots.extend([tree_linux, tree_macos])
        j_linux = os.path.join(export_dir, "linux.json")
        j_macos = os.path.join(export_dir, "macos.json")
        c1, o1 = run_cli(
            [
                "--export-json",
                j_linux,
                "--criterion-home",
                tree_linux,
                "--baseline",
                "head",
                "--label",
                "ubuntu-x86_64",
                "--host",
                "epyc",
                "--head-rev",
                "h" * 7,
            ]
        )
        c2, o2 = run_cli(
            [
                "--export-json",
                j_macos,
                "--criterion-home",
                tree_macos,
                "--baseline",
                "head",
                "--label",
                "macos-aarch64",
                "--host",
                "apple-m",
                "--head-rev",
                "h" * 7,
            ]
        )
        expect("export-json succeeds for both legs", c1 == 0 and c2 == 0, o1 + o2)
        cm, om = run_cli(
            [
                "--merge-matrix",
                j_linux,
                j_macos,
                "--expected-labels",
                "ubuntu-x86_64",
                "macos-aarch64",
            ]
        )
        expect(
            "merge-matrix renders cross-OS table",
            cm == 0
            and "| benchmark | macos-aarch64 | ubuntu-x86_64 |" in om
            and "| `g/a` | 95 ns | 120 ns |" in om,
            om,
        )

        # 10. Matrix validation refusals: missing expected label, duplicate label, mismatched rev, bad values.
        cm, om = run_cli(
            [
                "--merge-matrix",
                j_linux,
                "--expected-labels",
                "ubuntu-x86_64",
                "macos-aarch64",
            ]
        )
        expect(
            "missing expected matrix label fails without --allow-partial",
            cm == 1 and "missing expected matrix summary" in om,
            om,
        )
        cm, om = run_cli(
            [
                "--merge-matrix",
                j_linux,
                "--expected-labels",
                "ubuntu-x86_64",
                "macos-aarch64",
                "--allow-partial",
            ]
        )
        expect(
            "missing expected matrix label succeeds and flags partial with --allow-partial",
            cm == 0 and "partial results" in om,
            om,
        )

        cm, om = run_cli(["--merge-matrix", j_linux, j_linux])
        expect("duplicate runner label fails", cm == 1 and "duplicate runner label" in om, om)

        j_other_rev = os.path.join(export_dir, "other_rev.json")
        with open(j_other_rev, "w", encoding="utf-8") as handle:
            json.dump(
                {"label": "windows-x86_64", "host": "win", "rev": "deadbeef", "benchmarks": {"g/a": 100.0}},
                handle,
            )
        cm, om = run_cli(["--merge-matrix", j_linux, j_other_rev])
        expect("mismatched revisions fail", cm == 1 and "different revisions" in om, om)

        for tag, bad_val in (
            ("negative", -1.0),
            ("zero", 0.0),
            ("null", None),
            ("bool", True),
            ("nan", float("nan")),
        ):
            j_bad = os.path.join(export_dir, f"bad_{tag}.json")
            with open(j_bad, "w", encoding="utf-8") as handle:
                json.dump(
                    {"label": "windows-x86_64", "host": "win", "rev": "h" * 7, "benchmarks": {"g/a": bad_val}},
                    handle,
                    allow_nan=True,
                )
            cm, om = run_cli(["--merge-matrix", j_bad])
            expect(f"corrupt matrix value ({tag}) fails", cm == 1, om)
    finally:
        for root in roots:
            shutil.rmtree(root, ignore_errors=True)

    print("selftest:", "FAILED" if failures else "ok")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--criterion-home")
    parser.add_argument("--base-rev")
    parser.add_argument("--head-rev")
    parser.add_argument("--host", default="unknown")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--mode", choices=("ab", "head-only"), default="ab")
    parser.add_argument("--export-json")
    parser.add_argument("--baseline", default="head")
    parser.add_argument("--label", default="unknown")
    parser.add_argument("--merge-matrix", nargs="+")
    parser.add_argument("--expected-labels", nargs="+")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    if args.merge_matrix is not None:
        sys.stdout.write(
            merge_matrix(
                args.merge_matrix,
                expected_labels=args.expected_labels,
                allow_partial=args.allow_partial,
            )
        )
        return 0

    if args.export_json:
        if not args.criterion_home:
            parser.error("--criterion-home is required with --export-json")
        export_json(
            args.criterion_home,
            args.baseline,
            args.label,
            args.host,
            args.head_rev or "",
            args.export_json,
        )
        return 0

    if not (args.criterion_home and args.base_rev and args.head_rev):
        parser.error("--criterion-home, --base-rev and --head-rev are required")
    if args.rounds <= 0:
        parser.error("--rounds must be positive")

    if args.mode == "head-only":
        sys.stdout.write(
            report_head_only(
                args.criterion_home, args.base_rev, args.head_rev, args.host, args.rounds
            )
        )
    else:
        sys.stdout.write(
            report_ab(
                args.criterion_home, args.base_rev, args.head_rev, args.host, args.rounds
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
