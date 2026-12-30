#!/usr/bin/env bash
# The checks of .github/workflows/ci.yml on this PC, before pushing:
#   ci/local_check.sh          1-2 minutes once built: formatting, clippy, builds without GPU features, tests without models
#   ci/local_check.sh --full   also the tests that load real models from ~/models on the GPU (several minutes)
# Without a GPU or models, --full skips those tests by itself. GPU kernels: cargo test -p ocak-vk --lib.
set -euo pipefail
cd "$(dirname "$0")/.."
full=0
case "${1:-}" in
  --full) full=1 ;;
  "") ;;
  *) echo "usage: ci/local_check.sh [--full]" >&2; exit 2 ;;
esac

log=$(mktemp)
nohome=$(mktemp -d)
trap 'rm -rf "$log" "$nohome"' EXIT
step() { # name, command...: prints one line, and the output only when it fails
  local name=$1 t=$SECONDS
  shift
  if "$@" >"$log" 2>&1 </dev/null; then
    echo "ok    $name ($((SECONDS - t)) s$(awk '/^test result: ok/ { n += $4 } END { if (n) printf ", %d tests", n }' "$log"))"
  else
    echo "FAIL  $name"
    grep -nE '^(error|warning)|FAILED|panicked|^Diff in' "$log" | head -40 || true
    tail -60 "$log"
    exit 1
  fi
}
# The tests that need models look for them in $HOME/models and skip themselves when there are none.
tests() {
  if [ $full = 1 ]; then
    cargo test "$@"
  else
    CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}" RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" HOME="$nohome" \
      env -u OCAK_MODELS_DIR cargo test "$@"
  fi
}

step "formatting" cargo fmt --all --check
step "clippy" cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments -A clippy::needless_range_loop \
  -A clippy::type_complexity -D warnings
for f in "" vulkan hip; do
  step "engine with features: ${f:-none}" cargo check -p ocak-engine --no-default-features ${f:+--features "$f"}
done
step "unit tests" tests --workspace --exclude ocak-vk
step "shader limits" cargo test --workspace --lib -- shader_limits
# A model divided over the same GPU two and three times computes what the whole one does.
if [ $full = 1 ]; then
  for m in Qwen3-1.7B-Q4_K_M LFM2.5-2.6B-Q4_K_M; do
    m="${OCAK_MODELS_DIR:-$HOME/models}/$m.gguf"
    [ ! -f "$m" ] || step "split over several GPUs: $(basename "$m" .gguf)" env OCAK_SPLIT_MODEL="$m" \
      cargo test -p ocak-engine --lib -- --ignored split_matches_the_whole_model_bitwise
  done
fi
echo "local_check: all passed"
