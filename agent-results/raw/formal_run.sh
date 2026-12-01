#!/usr/bin/env bash
# PROFILEMSA-0004: merged-#2 original entry, 4-round ABBA, one arm per process.
# Only GCU 5; every child asserts device 5 + PCI 0000:83:00.0 and prints its env.
set -u
R="${R:?set R to the workspace root}"
cd "$R"
HERE="$R/agent-results/raw"
ROUNDS="${ROUNDS:-4}"
export PYTHONPATH="$R/src:$R:/opt/flagtree"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/profilemsa-0004-triton}"
unset FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET FLAG_ATTN_MSA_DECODE_HEAD_TILE \
      FLAG_ATTN_MSA_DECODE_EXPERIMENT FLAG_ATTN_MSA_PACKED_K \
      FLAG_ATTN_MSA_PHYS_PAGE FLAG_ATTN_MSA_EARLY_V_DMA

# decode arm A = shipped dispatch (head); arm B = opt-in single-chunk direct
# output with BLOCK_SIZE_H=8 (the fastest correct implementation of this shape).
# --shape uses the original entry's own format: batch,seq_len,num_kv_heads,num_heads
# (decode query length is fixed at 1 by the entry, which is the approved load
# B=1,Q=1,S=4096,KVH=16,QH=96).
run_arm () {  # $1=label  $2=A|B
  local label=$1 arm=$2
  if [ "$arm" = "B" ]; then
    env FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1 \
        taskset -c 160-191 timeout 1800 /flagos/bin/python "$HERE/formal_bench.py" \
        --mode decode --shape 1,4096,16,96 --label "$label"
  else
    taskset -c 160-191 timeout 1800 /flagos/bin/python "$HERE/formal_bench.py" \
        --mode decode --shape 1,4096,16,96 --label "$label"
  fi
}

for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then order="A B B A"; else order="B A A B"; fi
  i=0
  for arm in $order; do
    i=$((i + 1))
    run_arm "r${r}-${arm}${i}" "$arm" || echo "[arm-failed] r${r} ${arm}${i}"
  done
done
echo "[run-done] rounds=${ROUNDS}"
