#!/bin/bash
# Power A/B: tools/pwr.sh SECONDS "label|ENV=.. ENV=.." ...   (on an otherwise idle GPU; any directory)
# Per variant: nvidia-smi sampler at 250 ms during `build/bench 24576 25600 8192 SECONDS`, first 5 s dropped.
# Prints: label TH/s W TH/W MHz C
S=${1:-25}; shift
cd "$(dirname "$0")/.."
for v in "$@"; do
  lab=${v%%|*}; envs=${v#*|}
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  f=$(mktemp)
  nvidia-smi --query-gpu=power.draw.instant,clocks.sm,temperature.gpu --format=csv,noheader,nounits -lms 250 > "$f" &
  sp=$!
  out=$(env $envs build/bench 24576 25600 8192 "$S" 2>&1 | tail -1)
  kill $sp; wait $sp 2>/dev/null
  ths=$(echo "$out" | grep -o '[0-9.]* TH/s' | cut -d' ' -f1)
  awk -F', *' -v lab="$lab" -v ths="$ths" -v u0="$u" -v S="$S" 'NR>20 && NR<=4*S {w+=$1; c+=$2; t+=$3; n++}
    END {printf "%-14s util0=%s%%  %6.1f TH/s  %6.1f W  %.4f TH/W  %4.0f MHz  %4.1f C  (n=%d)\n", lab, u0, ths, w/n, ths/(w/n), c/n, t/n, n}' "$f"
  rm -f "$f"
  sleep 3
done
