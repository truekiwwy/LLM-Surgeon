#!/usr/bin/env bash
# Runs cargo on surgeon with the in-process ROCm engine (feature rocm), on Linux or WSL2:
#
#   packaging/rocm-cargo.sh build --release
#   packaging/rocm-cargo.sh test --lib backend::
#
# The ROCm forks of candle and mistral.rs (branch rocm-7.2-gfx1102) sit side by side in
# ROCM_FORKS_DIR (default ~/src). They are patched in with --config, so Cargo.toml and the
# shared Cargo.lock keep the crates.io sources: run it from a Linux clone, whose Cargo.lock
# gets the fork paths. Running surgeon on the GPU then needs the ROCm environment
# (HSA_ENABLE_DXG_DETECTION=1 under WSL2, GPU_MAX_HW_QUEUES=1).
set -euo pipefail

cd "$(dirname "$0")/.."
case "$PWD" in
  /mnt/*)
    echo "rocm-cargo: run from a Linux clone, not from $PWD (its Cargo.lock would get the fork paths)" >&2
    exit 1
    ;;
esac
forks="${ROCM_FORKS_DIR:-$HOME/src}"
for dir in "$forks/candle/candle-core" "$forks/mistral.rs/mistralrs"; do
  [ -d "$dir" ] || { echo "rocm-cargo: $dir not found (set ROCM_FORKS_DIR)" >&2; exit 1; }
done
# The fork builds its kernels for gfx1151 when no arch is given: never guess it.
[ -n "${CANDLE_ROCM_ARCH:-}" ] || {
  echo "rocm-cargo: set CANDLE_ROCM_ARCH to the GPU's gfx target (rocminfo)" >&2
  exit 1
}
[ $# -ge 1 ] || { echo "usage: rocm-cargo.sh <cargo subcommand> [args]" >&2; exit 2; }

sub="$1"
shift
patch() { printf 'patch.crates-io.%s.path="%s"' "$1" "$2"; }
config=(
  --config "$(patch mistralrs "$forks/mistral.rs/mistralrs")"
  --config "$(patch candle-core "$forks/candle/candle-core")"
  --config "$(patch candle-nn "$forks/candle/candle-nn")"
  --config "$(patch candle-transformers "$forks/candle/candle-transformers")"
)
# The clone starts from the crates.io lock, where the forks' versions are not used until
# updated: mistralrs first (it drops the candle 0.10 that 0.8.1 brought), then candle.
if ! grep -A1 '^name = "mistralrs"$' Cargo.lock | grep -q '^version = "0\.9'; then
  cargo update "${config[@]}" -p mistralrs
  cargo update "${config[@]}" -p candle-core@0.11.1 -p candle-nn@0.11.1 -p candle-transformers@0.11.1
fi
# mistralrs/rocm and candle-core/rocm exist in the forks only, hence here and not in Cargo.toml.
exec cargo "$sub" --features rocm,mistralrs/rocm,candle-core/rocm "${config[@]}" "$@"
