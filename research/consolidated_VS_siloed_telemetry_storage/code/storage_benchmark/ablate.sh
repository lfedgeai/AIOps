#!/usr/bin/env bash
# One fresh session per profile, same corpus. Usage: ./ablate.sh [traces] [runs] [rounds] [seed] [profiles...]
set -uo pipefail
cd "$(dirname "$0")"
n=${1:-20000}; runs=${2:-5}; rounds=${3:-4}; seed=${4:-45}; shift $(( $# < 4 ? $# : 4 ))
profiles=${*:-default label loki1m loki5m tempo all1m all5m}
for p in $profiles; do
  echo "=== $p $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  PROFILE=$p ./run.sh "$n" "$runs" "$rounds" "$seed" > "out/ablate_${n}_s${seed}_$p.log" 2>&1 || echo "FAILED $p (see out/ablate_${n}_s${seed}_$p.log)"
done
docker compose down -v >/dev/null 2>&1
echo "=== done $(date +%T)"
