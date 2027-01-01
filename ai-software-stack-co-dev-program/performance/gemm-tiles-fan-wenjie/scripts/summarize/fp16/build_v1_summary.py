#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从板端三 session V1 日志汇总 official / wide4 / p2b_ime2_v1 结果，输出 JSONL 与摘要 JSON。"""
import json, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LOG_DIR = os.path.join(ROOT, "logs", "fp16")
OUT_DIR = os.path.join(ROOT, "results", "fp16")
SHAPES = [(784, 512, 128), (208, 128, 1152), (1472, 64, 256), (8, 8, 128), (8, 64, 64)]
SESSIONS = (1, 2, 3)
VARIANTS = {"official_ime2_v2": ("official", "official_ime2_v2"),
            "self_wide4": ("wide4", "p2b_ime2_wide4"),
            "self_v1": ("v1", "p2b_ime2_v1")}
COMPUTE_ROOF = 7500.0 / 8.0
MEM_PEAK = 51.2

def parse_check(txt, prefix):
    m = re.search(rf"^CHECK {prefix}_vs_scalar bad=(\d+) max_abs=([0-9.eE+-]+)", txt, re.M)
    bad, mx = (int(m.group(1)), float(m.group(2))) if m else (None, None)
    m2 = re.search(rf"\| {prefix}_vs_official max_abs=([0-9.eE+-]+) exact_bits=(\d+)/(\d+)", txt)
    mx_off = float(m2.group(1)) if m2 else None
    exact = (int(m2.group(2)), int(m2.group(3))) if m2 else (None, None)
    return bad, mx, mx_off, exact

records = []
per_shape = {}
for M, N, K in SHAPES:
    shape = f"{M}x{N}x{K}"
    per_shape[shape] = {"M": M, "N": N, "K": K, "sessions": []}
    for s in SESSIONS:
        path = os.path.join(LOG_DIR, f"p2b_ime2_v1_{shape}_s{s}.log")
        txt = open(path, encoding="utf-8").read()
        checks = {v: parse_check(txt, v) for v in ("official", "wide4", "v1")}
        info = re.search(r"^INFO (.*)$", txt, re.M)
        session_rows = {}
        for line in txt.splitlines():
            if not line.startswith("RESULT "):
                continue
            r = json.loads(line[len("RESULT "):])
            if r["variant"] not in VARIANTS:
                continue
            vname, kname = VARIANTS[r["variant"]]
            bad, mx_scalar, mx_off, exact = checks[vname]
            rec = {
                "session": f"s{s}", "variant": r["variant"], "kernel": kname,
                "order": r["order"], "M": M, "N": N, "K": K,
                "dtype": r["dtype"], "epi": r["epi"], "pass": r["pass"],
                "scalar_bad": bad, "scalar_max_abs": mx_scalar,
                "vs_official_max_abs": mx_off,
                "exact_bits_vs_official": exact[0] if vname != "official" else None,
                "exact_bits_total": exact[1] if vname != "official" else None,
                "iters": r["iters"], "warmup": r["warmup"], "rounds": r["rounds"],
                "median_ns": round(r["median_ns"], 3),
                "min_ns": round(r["min_ns"], 3),
                "gops": round(r["gops"], 4),
                "bytes": r["bytes"], "arithmetic_intensity": r["ai"],
                "pack_ns": r["pack_ns"],
                "cycles_per_macro_kc": r["cycles_per_macro_kc"],
                "cpu": r["cpu"], "march": r["march"],
                "per_round_ns": [round(x, 3) for x in r["per_round_ns"]],
                "log": os.path.basename(path),
            }
            records.append(rec)
            session_rows[vname] = rec
        per_shape[shape]["sessions"].append(session_rows)

jsonl_path = os.path.join(OUT_DIR, "p2b_ime2_v1.jsonl")
with open(jsonl_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

summary_rows = []
for M, N, K in SHAPES:
    shape = f"{M}x{N}x{K}"
    sess = per_shape[shape]["sessions"]
    def med_g(v): return statistics.median(x[v]["gops"] for x in sess)
    def med_ns(v): return statistics.median(x[v]["median_ns"] for x in sess)
    og, wg, vg = med_g("official"), med_g("wide4"), med_g("v1")
    flop = 2.0 * M * N * K
    byt = 2 * (M * K + K * N + M * N)
    ai = flop / byt
    roof = min(COMPUTE_ROOF, ai * MEM_PEAK)
    v_ns = med_ns("v1")
    v1_bw = byt / v_ns
    rel_v1_wide4 = [(x["v1"]["gops"] / x["wide4"]["gops"] - 1.0) * 100.0 for x in sess]
    rel_v1_off = [(x["v1"]["gops"] / x["official"]["gops"] - 1.0) * 100.0 for x in sess]
    v1_checks = [(x["v1"]["vs_official_max_abs"], x["v1"]["exact_bits_vs_official"], x["v1"]["exact_bits_total"], x["v1"]["scalar_bad"]) for x in sess]
    assert all(c[0] == 0.0 and c[1] == c[2] and c[3] == 0 for c in v1_checks), (shape, v1_checks)
    row = {
        "shape": shape, "M": M, "N": N, "K": K, "flops": flop, "bytes": byt,
        "arithmetic_intensity": round(ai, 4),
        "mem_roof_gops": round(ai * MEM_PEAK, 1),
        "compute_roof_gops_official_basis": COMPUTE_ROOF,
        "roof_gops": round(roof, 1),
        "official_gops_median": round(og, 4),
        "wide4_gops_median": round(wg, 4),
        "v1_gops_median": round(vg, 4),
        "official_gops_per_session": [round(x["official"]["gops"], 4) for x in sess],
        "wide4_gops_per_session": [round(x["wide4"]["gops"], 4) for x in sess],
        "v1_gops_per_session": [round(x["v1"]["gops"], 4) for x in sess],
        "official_ns_median": round(med_ns("official"), 3),
        "wide4_ns_median": round(med_ns("wide4"), 3),
        "v1_ns_median": round(v_ns, 3),
        "v1_vs_wide4_pct_per_session": [round(x, 2) for x in rel_v1_wide4],
        "v1_vs_wide4_pct_median": round((vg / wg - 1.0) * 100.0, 2),
        "v1_vs_official_pct_per_session": [round(x, 2) for x in rel_v1_off],
        "v1_vs_official_pct_median": round((vg / og - 1.0) * 100.0, 2),
        "speedup_vs_wide4": round(vg / wg, 4),
        "v1_eff_bw_gbs": round(v1_bw, 4),
        "v1_bw_pct_of_51_2": round(v1_bw / MEM_PEAK * 100.0, 2),
        "v1_pct_of_roof": round(vg / roof * 100.0, 2),
        "v1_vs_official_max_abs": 0.0,
        "v1_exact_bits": v1_checks[0][1],
        "v1_exact_bits_total": v1_checks[0][2],
        "v1_scalar_bad": 0,
        "v1_scalar_max_abs_per_session": [x["v1"]["scalar_max_abs"] for x in sess],
        "correctness": "v1_vs_official max_abs=0, exact_bits=M*N; scalar bad=0 (all 3 sessions)",
    }
    summary_rows.append(row)

out = {
    "variant": "p2b_ime2_v1 (IME2 16x32x8, B pair of 2 kc via one vl8re16.v single buffer; acc16 + A8 + B8)",
    "official": "spine-kernel spe_mmt4d_v2 IME2 16x32x8 EPILOGUE_NONE",
    "board": "K3 A100 cpu8, VLEN=128B, march=0x2018080a064, ime=2, 1.8GHz nominal",
    "method": "same process, same packed buffers, interleaved official/wide4/v1 per round with alternating order, 3 independent sessions; pack outside timing; median of per-round mean",
    "sessions": 3,
    "compute_roof_gops_official_basis": COMPUTE_ROOF,
    "mem_peak_gbs": MEM_PEAK,
    "shapes": summary_rows,
}
with open(os.path.join(OUT_DIR, "p2b_v1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

for r in summary_rows:
    print(f"{r['shape']:>12} official={r['official_gops_median']:8.3f} wide4={r['wide4_gops_median']:8.3f} "
          f"v1={r['v1_gops_median']:8.3f} v1/wide4={r['v1_vs_wide4_pct_median']:+6.2f}% "
          f"v1/off={r['v1_vs_official_pct_median']:+7.2f}% sessions={r['v1_vs_wide4_pct_per_session']} "
          f"bw={r['v1_eff_bw_gbs']:.3f} roof={r['roof_gops']} exact={r['v1_exact_bits']}/{r['v1_exact_bits_total']}")
