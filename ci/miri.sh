#!/usr/bin/env bash
# Unified Miri runner for radex.
#
# Usage: ci/miri.sh <sb|tb> <target>...
#
# Runs `radex` tests under Stacked Borrows (`sb`) or Tree Borrows (`tb`) for
# every target in order, parallelizing each target's tests across all runner
# cores via `ci/miri_run.py`. Continues after a failure, prints one status line
# per target, and fails at the end listing every failed target.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <sb|tb> <target>..." >&2
  exit 2
fi

model="$1"
shift

base_miriflags="-Zmiri-strict-provenance -Zmiri-disable-isolation -Zmiri-symbolic-alignment-check"
case "$model" in
  sb) export MIRIFLAGS="$base_miriflags" ;;
  tb) export MIRIFLAGS="$base_miriflags -Zmiri-tree-borrows" ;;
  *)
    echo "error: unknown aliasing model '$model' (expected sb or tb)" >&2
    exit 2
    ;;
esac

if [ "$(uname)" = "Linux" ]; then
  pkgs=()
  for target in "$@"; do
    case "$target" in
      aarch64-unknown-linux-gnu) pkgs+=(gcc-aarch64-linux-gnu) ;;
      i686-unknown-linux-gnu) pkgs+=(gcc-multilib) ;;
      powerpc64-unknown-linux-gnu) pkgs+=(gcc-powerpc64-linux-gnu) ;;
      s390x-unknown-linux-gnu) pkgs+=(gcc-s390x-linux-gnu) ;;
      riscv64gc-unknown-linux-gnu) pkgs+=(gcc-riscv64-linux-gnu) ;;
    esac
  done
  if [ "${#pkgs[@]}" -gt 0 ]; then
    sudo apt-get update && sudo apt-get install -y "${pkgs[@]}" || exit 1
  fi
fi

rustup toolchain install nightly --no-self-update --component miri --component rust-src || exit 1
rustup override set nightly || exit 1
python3 -B ci/miri_run.py --selftest || exit 1

failed=()
summary=()

for target in "$@"; do
  start_s="$(date +%s)"
  echo "::group::miri ${model} ${target}"
  if cargo miri setup --target "$target" && python3 -B ci/miri_run.py --package radex --target "$target"; then
    rc=0
  else
    rc=$?
  fi
  echo "::endgroup::"
  elapsed=$(( $(date +%s) - start_s ))
  if [ "$rc" -eq 0 ]; then
    line="[ok]   miri-${model}-${target} (${elapsed}s)"
  else
    line="[FAIL] miri-${model}-${target} (${elapsed}s, exit ${rc})"
    failed+=("$target")
  fi
  echo "$line"
  summary+=("$line")
done

echo ""
echo "=== miri summary (${model}) ==="
for line in "${summary[@]}"; do
  echo "  $line"
done

if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::miri (${model}) failed for ${#failed[@]} target(s): ${failed[*]}"
  exit 1
fi
