#!/bin/bash
# gate.sh <test_gpu binary> [rounds=2]: bit-exact gate for the persistent kernel. Each round runs the
# full GPU test with the default grid and with PEARL_GRID=1,2,3,7 (forces several tiles per CTA,
# which the small test shapes otherwise never do), each under a timeout. Prints pass/total.
t=$1; R=${2:-2}; pass=0; tot=0
for r in $(seq $R); do
  for g in "" 1 2 3 7; do
    tot=$((tot+1))
    out=$(cd $(dirname $t) && if [ -n "$g" ]; then export PEARL_GRID=$g; else unset PEARL_GRID; fi; timeout ${T:-300} ./$(basename $t) 2>&1); rc=$?
    if echo "$out" | grep -q "GPU TEST: .* ok"; then pass=$((pass+1)); else
      echo "FAIL grid=${g:-default} round $r rc=$rc: $(echo "$out" | grep -E "FAILED|differing hashes [1-9]|CUDA|error|GPU TEST" | head -5 | tr '\n' ' ')"; fi
  done
done
echo "GATE $(basename $t): $pass/$tot ok"
[ $pass = $tot ]
