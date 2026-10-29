#!/usr/bin/env bash
# Fetch the audio-metrics reference code (Stability AI, MIT) used for FD_openl3 / CLAP / KLD.
# It is not redistributed in this repository. It is cloned once into
#   stable-audio-metrics/
# and linked into every evaluator that expects it next to itself.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$ROOT/stable-audio-metrics"

if [ ! -d "$DEST/src" ]; then
  git clone --depth 1 https://github.com/Stability-AI/stable-audio-metrics "$DEST"
fi
echo "[ok] $DEST"

# FD_openl3 reference statistics of the AudioCaps test set used in the paper (1 channel, 44.1 kHz,
# hop 0.5 s, no batching). The upstream repository ships only the 2-channel version.
REF="$DEST/load/openl3_fd/audiocaps-test__channels1__44100__openl3env__openl3hopsize0.5__batchFalse.npz"
[ -e "$REF" ] || cp "$ROOT/reference_stats/audiocaps_test_openl3_fd.npz" "$REF"

for d in dp online online_composition; do
  link="$ROOT/experiments/lib/$d/metrics/stable-audio-metrics"
  [ -e "$link" ] || ln -s "$DEST" "$link"
done
echo "[ok] linked into experiments/lib/*/metrics/"
