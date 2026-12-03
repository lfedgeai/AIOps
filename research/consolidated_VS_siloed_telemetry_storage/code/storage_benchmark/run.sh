#!/usr/bin/env bash
# Fresh stack -> generate -> wait -> benchmark. Usage: [PROFILE=tuned] ./run.sh [traces] [runs per round] [rounds] [seed]
set -euo pipefail
cd "$(dirname "$0")"
# Siloed retrieval tuning (config/tuned, docker-compose.tuned.yml). Each profile switches on parts:
#   label  Loki severity stream label      loki1m / loki5m  Loki query split + concurrency
#   tempo  Tempo workers + job size        all1m = label + loki1m + tempo, all5m = label + loki5m + tempo
#   tuned  = label: the only part that helped in the ablation (results/ablation)
export PROFILE=${PROFILE:-default}
label() { export COLLECTOR_CONFIG=./config/tuned/collector.yaml LOKI_SEVERITY_LABEL=1; }
loki() { export LOKI_SPLIT=$1 LOKI_MAX_CONCURRENT=16 LOKI_MAX_PAR=64 LOKI_TSDB_PAR=256; }
tempo() { export TEMPO_WORKERS=8 TEMPO_JOB_BYTES=10485760 TEMPO_INGESTER_SHARDS=8; }
case $PROFILE in
  default) ;;
  stock) ;;                     # the override with stock values: must behave like default
  label) label ;;
  loki1m) loki 1m ;;
  loki5m) loki 5m ;;
  tempo) tempo ;;
  all1m) label; loki 1m; tempo ;;
  all5m) label; loki 5m; tempo ;;
  tuned) label ;;
  *) echo "unknown PROFILE $PROFILE" >&2; exit 2 ;;
esac
[ "$PROFILE" = default ] || export COMPOSE_FILE=docker-compose.yml:docker-compose.tuned.yml
mkdir -p out
docker run --rm -u "$(id -u):$(id -g)" -e GOCACHE=/tmp/gc -e CGO_ENABLED=0 -v "$PWD/correlate_go:/src:ro" -v "$PWD/out:/out" -w /src golang:1.27-alpine sh -c 'go vet ./... && go build -o /out/correlate .'
docker compose down -v >/dev/null 2>&1
docker compose up -d >/dev/null 2>&1
for _ in $(seq 60); do curl -sf -o /dev/null http://127.0.0.1:33100/ready && curl -sf -o /dev/null http://127.0.0.1:33200/ready && curl -sf -X POST -H 'Content-Type: application/json' -d '{}' -o /dev/null http://127.0.0.1:34318/v1/logs && break; sleep 2; done
n=${1:-20000}; seed=${4:-45}; tag="${n}_s${seed}"; rtag="$tag"; [ "$PROFILE" = default ] || rtag="${tag}_$PROFILE"
python3 generate.py --traces "$n" --seed "$seed" --out "out/corpus_$tag.json"
sleep "${SETTLE:-45}"   # let the stores cut blocks and merge parts
python3 bench.py --corpus "out/corpus_$tag.json" --runs "${2:-10}" --rounds "${3:-4}" --out "out/results_$rtag.json"
