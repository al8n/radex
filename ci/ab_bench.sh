#!/usr/bin/env bash
# Runs Criterion benchmarks on a base revision and the checked-out head in one
# runner job using alternating ABBA rounds, for `.github/workflows/benchmark.yml`.
#
# Usage: ci/ab_bench.sh <base-rev> <work-dir>
#
# Environment variables:
#   AB_ROUNDS           Number of alternating rounds (default: 2 => A B B A).
#   AB_FILTER           Optional Criterion benchmark regex filter (default: empty).
#   AB_TARGET_RUSTFLAGS Per-target rustflags scoped via CARGO_TARGET_<TRIPLE>_RUSTFLAGS
#                       (default: "-C llvm-args=-align-all-functions=6").
#
# Checks `<base-rev>` out into a detached worktree inside `<work-dir>/base`,
# builds Criterion bench targets (excluding the Callgrind `icount` binary) with
# `--target <host>` and scoped `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` so proc-macros
# and build scripts are unaffected, then executes the built executables directly
# in alternating ABBA order (`base_r1`, `head_r1`, `head_r2`, `base_r2`, ...).
#
# When `<base-rev>` lacks any Criterion bench target in common with `head` (such
# as the PR that first introduces the benchmark suite), records `head-only` in
# `<work-dir>/mode.txt` and measures `head` alone as a clean baseline.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <base-rev> <work-dir>" >&2
  exit 2
fi

base_rev="$1"
work="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$2")"
head_tree="$(pwd -P)"
base_tree="$work/base"
criterion_home="$work/criterion"
rounds="${AB_ROUNDS:-2}"
filter="${AB_FILTER:-}"
extra_target_flags="${AB_TARGET_RUSTFLAGS--C llvm-args=-align-all-functions=6}"

if ! [[ "$rounds" =~ ^[1-9][0-9]*$ ]]; then
  echo "::error::AB_ROUNDS must be a positive integer (got: '$rounds')" >&2
  exit 2
fi

if [ -e "$base_tree" ]; then
  echo "::error::base worktree path '$base_tree' already exists; pass a fresh work-dir" >&2
  exit 1
fi
if [ -d "$criterion_home" ] && [ -n "$(ls -A "$criterion_home" 2>/dev/null || true)" ]; then
  echo "::error::criterion home '$criterion_home' is non-empty; pass a fresh work-dir to avoid mixing stale estimates" >&2
  exit 1
fi

host_triple="$(rustc -vV | awk '/^host:/ && !found {print $2; found=1}')"
if [ -z "$host_triple" ]; then
  echo "::error::failed to determine rustc host triple" >&2
  exit 1
fi
target_rustflags_var="CARGO_TARGET_$(printf '%s' "$host_triple" | tr '[:lower:]-' '[:upper:]_')_RUSTFLAGS"
target_flags="${extra_target_flags:+$extra_target_flags }-C symbol-mangling-version=v0"

mkdir -p "$work" "$criterion_home"

created_worktree=0
cleanup() {
  if [ "$created_worktree" -eq 1 ] && [ -e "$base_tree" ]; then
    git -C "$head_tree" worktree remove --force "$base_tree" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

git -C "$head_tree" worktree add --detach "$base_tree" "$base_rev"
created_worktree=1

# Criterion regression bench targets declared by package `radex`, excluding the Callgrind
# `icount` harness and the standalone `sdd_vs_arc_swap` head-to-head comparison bench.
benches() {
  cargo metadata --no-deps --format-version 1 --manifest-path "$1/Cargo.toml" \
    | python3 -c '
import json, sys
for package in json.load(sys.stdin)["packages"]:
    if package.get("name") != "radex":
        continue
    for target in package["targets"]:
        if "bench" in target["kind"] and target["name"] not in ("icount", "sdd_vs_arc_swap"):
            print(target["name"])
' | sort
}

extract_exes() {
  local build_json="$1"
  local out_json="$2"
  python3 - "$build_json" "$out_json" <<'PY'
import json, sys

exes = {}
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        target = msg.get("target") or {}
        if exe and "bench" in (target.get("kind") or []):
            exes[target["name"]] = exe

with open(sys.argv[2], "w", encoding="utf-8") as out:
    json.dump(exes, out, indent=2)
PY
}

lookup_exe() {
  local exes_json="$1"
  local bench_name="$2"
  python3 - "$exes_json" "$bench_name" <<'PY'
import json, sys
exes = json.load(open(sys.argv[1], encoding="utf-8"))
exe = exes.get(sys.argv[2])
if not exe:
    raise SystemExit(f"missing built executable for bench `{sys.argv[2]}` in `{sys.argv[1]}`")
print(exe)
PY
}

benches "$base_tree" >"$work/benches-base"
benches "$head_tree" >"$work/benches-head"

common=()
while IFS= read -r line; do
  if [ -n "$line" ]; then
    common+=("$line")
  fi
done < <(comm -12 "$work/benches-base" "$work/benches-head")

head_benches=()
while IFS= read -r line; do
  if [ -n "$line" ]; then
    head_benches+=("$line")
  fi
done <"$work/benches-head"

only_base="$(comm -23 "$work/benches-base" "$work/benches-head" | paste -sd ' ' -)"
only_head="$(comm -13 "$work/benches-base" "$work/benches-head" | paste -sd ' ' -)"
[ -z "$only_base" ] || echo "only the base declares, so not compared: $only_base"
[ -z "$only_head" ] || echo "only the head declares: $only_head"

if [ "${#head_benches[@]}" -eq 0 ]; then
  echo "::error::the head declares no Criterion bench targets in package \`radex\`" >&2
  exit 1
fi

build_side() {
  local side_name="$1"
  local tree="$2"
  local target_dir="$3"
  shift 3
  local bench_args=()
  local b
  for b in "$@"; do
    bench_args+=(--bench "$b")
  done
  (
    cd "$tree"
    env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS "${target_rustflags_var}=${target_flags}" \
      CARGO_TARGET_DIR="$target_dir" \
      cargo bench -p radex --target "$host_triple" "${bench_args[@]}" --no-run --message-format=json
  ) >"$work/build-${side_name}.json"
  extract_exes "$work/build-${side_name}.json" "$work/exes-${side_name}.json"
}

run_exe() {
  local exe="$1"
  local baseline="$2"
  local args=(--bench --quick --save-baseline "$baseline")
  if [ -n "$filter" ]; then
    args+=("$filter")
  fi
  CRITERION_HOME="$criterion_home" "$exe" "${args[@]}"
}

echo "host triple: $host_triple"
echo "scoped flags: ${target_rustflags_var}=${target_flags}"
echo "rounds: $rounds | filter: ${filter:-<all>}"

if [ "${#common[@]}" -eq 0 ]; then
  echo "head-only" >"$work/mode.txt"
  echo "::notice::base revision ${base_rev} lacks common Criterion bench targets; running head-only baseline (${head_benches[*]})"

  echo "::group::build head benches"
  build_side head "$head_tree" "$work/target-head" "${head_benches[@]}"
  echo "::endgroup::"

  for bench in "${head_benches[@]}"; do
    head_exe="$(lookup_exe "$work/exes-head.json" "$bench")"
    for round in $(seq 1 "$rounds"); do
      echo "::group::$bench head round $round/$rounds"
      run_exe "$head_exe" "head_r${round}"
      echo "::endgroup::"
    done
  done
  exit 0
fi

echo "ab" >"$work/mode.txt"

echo "::group::build both sides"
build_side base "$base_tree" "$work/target-base" "${common[@]}"
build_side head "$head_tree" "$work/target-head" "${common[@]}"
echo "::endgroup::"

for bench in "${common[@]}"; do
  base_exe="$(lookup_exe "$work/exes-base.json" "$bench")"
  head_exe="$(lookup_exe "$work/exes-head.json" "$bench")"
  for round in $(seq 1 "$rounds"); do
    if [ $((round % 2)) -eq 1 ]; then
      order=(base head)
    else
      order=(head base)
    fi
    for side in "${order[@]}"; do
      echo "::group::$bench $side round $round/$rounds"
      if [ "$side" = "base" ]; then
        run_exe "$base_exe" "base_r${round}"
      else
        run_exe "$head_exe" "head_r${round}"
      fi
      echo "::endgroup::"
    done
  done
done
