#!/usr/bin/env bash
# PROFILEMSA-0003 provenance rerun (issued as PROFILEMSA-0004 corrective work).
#
# Goal: give PROFILEMSA-0003 the citation it lacked -- every measured process
# must print the commit AND the sha256 of the bytes it actually imported, so the
# number can be tied to a revision instead of to "a dirty tree at 2882a86".
#
# It measures the PROFILEMSA-0003 checkout in place and read-only:
# PROFILEMSA_REPO points the driver's sys.path at that tree, and the driver only
# reads from it (git rev-parse / git status / open(...,'rb')).  Nothing is
# written into the PROFILEMSA-0003 workspace.
#
# Workload: the same merged-#2 original entry (do_bench warmup=200 rep=300
# median), same shapes, same seeds, same A/B toggles as the 0003 formal run:
#   decode  shape 1,4096,16,96    A=shipped            B=FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1
#   prefill shape 1,8192,16,96    A=shipped            B=FLAG_ATTN_MSA_EARLY_V_DMA=1
set -u
R="${R:?set R to the PROFILEMSA-0004 workspace root}"
P3="${P3:?set P3 to the PROFILEMSA-0003 checkout}"
ROUNDS="${ROUNDS:-4}"
export PYTHONPATH="$P3/src:$P3:/opt/flagtree"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/profilemsa-0003-provenance-triton}"
export PROFILEMSA_REPO="$P3"
unset FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET FLAG_ATTN_MSA_DECODE_HEAD_TILE \
      FLAG_ATTN_MSA_DECODE_EXPERIMENT FLAG_ATTN_MSA_PACKED_K \
      FLAG_ATTN_MSA_PHYS_PAGE FLAG_ATTN_MSA_EARLY_V_DMA

DRIVER="$R/agent-results/raw/formal_bench.py"

run_arm () {  # $1=label  $2=mode  $3=A|B
  local label=$1 mode=$2 arm=$3 shape
  if [ "$mode" = "decode" ]; then shape="1,4096,16,96"; else shape="1,8192,16,96"; fi
  local extra=()
  if [ "$arm" = "B" ]; then
    if [ "$mode" = "decode" ]; then
      extra=(FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1)
    else
      extra=(FLAG_ATTN_MSA_EARLY_V_DMA=1)
    fi
  fi
  env "${extra[@]}" taskset -c 160-191 timeout 2400 /flagos/bin/python "$DRIVER" \
      --mode "$mode" --shape "$shape" --label "$label"
}

for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then order="A B B A"; else order="B A A B"; fi
  for mode in decode prefill; do
    i=0
    for arm in $order; do
      i=$((i + 1))
      run_arm "r${r}-${mode}-${arm}${i}" "$mode" "$arm" \
        || echo "[arm-failed] r${r} ${mode} ${arm}${i}"
    done
  done
done
echo "[run-done] rounds=${ROUNDS}"
