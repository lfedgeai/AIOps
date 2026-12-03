#!/usr/bin/env python3
"""Summarize an ablation sweep (ablate.sh): p50 per task, arm and profile, plus Loki and Tempo time.

Usage: python3 ablate_report.py [traces] [seed] [profiles...]
"""
import json, os, sys
from pathlib import Path

n, seed = (sys.argv[1:3] + ["20000", "45"][len(sys.argv[1:3]):])[:2]
profiles = sys.argv[3:] or ["default", "label", "loki1m", "loki5m", "tempo", "all1m", "all5m"]
res = {}
for p in profiles:
    f = Path(sys.argv[0]).parent / os.environ.get("RESULTS", "out") / (f"results_{n}_s{seed}.json" if p == "default" else f"results_{n}_s{seed}_{p}.json")
    if f.exists():
        r = json.loads(f.read_text())
        if r.get("errors"): print(f"{p}: WRONG ANSWERS {r['errors']}")
        res[p] = r
profiles = [p for p in profiles if p in res]
p50 = lambda v, k="total_ms": v.get(k, {}).get("p50")
cell = lambda x: f"{x:.1f}" if x is not None else "–"

print(f"## p50 total ms, {n} traces, seed {seed}\n")
print("| Task | Arm | " + " | ".join(profiles) + " |")
print("|---|---|" + "---:|" * len(profiles))
for task in res[profiles[0]]["tasks"]:
    arms = res[profiles[0]]["tasks"][task]
    for arm in arms:
        print(f"| {task} | {arm} | " + " | ".join(cell(p50(res[p]["tasks"][task].get(arm, {}))) for p in profiles) + " |")
    best = [min(p50(v) for a, v in res[p]["tasks"][task].items() if not a.startswith("clickhouse")) for p in profiles]
    ch = [p50(res[p]["tasks"][task]["clickhouse"]) for p in profiles]
    print(f"| {task} | **best siloed** | " + " | ".join(f"**{cell(b)}**" for b in best) + " |")
    print(f"| {task} | best siloed / ClickHouse | " + " | ".join(f"{b / c:.1f}x" for b, c in zip(best, ch)) + " |")

print(f"\n## Backend time p50 ms (Loki / Tempo), siloed arms\n")
print("| Task | Arm | " + " | ".join(profiles) + " |")
print("|---|---|" + "---:|" * len(profiles))
for task in res[profiles[0]]["tasks"]:
    for arm in res[profiles[0]]["tasks"][task]:
        if arm.startswith("clickhouse"): continue
        vals = []
        for p in profiles:
            v = res[p]["tasks"][task].get(arm, {})
            vals.append(f"{cell(p50(v, 'loki_ms'))} / {cell(p50(v, 'tempo_ms'))}")
        print(f"| {task} | {arm} | " + " | ".join(vals) + " |")
print("\nHost load (1 min) per profile: " + ", ".join(f"{p} {max(l[0] for l in res[p]['host']['load']):.1f}" for p in profiles))
