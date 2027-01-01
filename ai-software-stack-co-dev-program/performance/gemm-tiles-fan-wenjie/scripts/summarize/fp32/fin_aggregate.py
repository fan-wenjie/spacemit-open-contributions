#!/usr/bin/env python3
"""Aggregate fin_s{1,2,3}.log canonical benchmark output.

Only reads the final benchmark logs in this directory and writes derived JSON/MD.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG_ROOT = ROOT / "logs" / "fp32"
OUT_ROOT = ROOT / "results" / "fp32"
SESSIONS = ["s1", "s2", "s3"]
VARIANT_ORDER = ["official", "lm2c", "f32_wide4", "f32s_small"]
SHAPE_ORDER = [
    (784, 512, 128),
    (208, 128, 1152),
    (1472, 64, 256),
    (8, 8, 128),
    (8, 64, 64),
    (8, 8, 64),
    (8, 8, 256),
    (16, 8, 128),
    (8, 16, 128),
    (16, 16, 128),
]


def parse_json_line(line: str, marker: str):
    if not line.startswith(marker):
        return None
    return json.loads(line[len(marker):].strip())


def median(xs):
    return statistics.median(xs)


def fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{digits}f}"


def main():
    rows = []
    rounds = []
    checks = []
    for session in SESSIONS:
        path = LOG_ROOT / f"fin_{session}.log"
        for raw in path.read_text().splitlines():
            if raw.startswith("RESULT "):
                d = parse_json_line(raw, "RESULT ")
                d["_log"] = path.name
                rows.append(d)
            elif raw.startswith("ROUND "):
                d = parse_json_line(raw, "ROUND ")
                d["_log"] = path.name
                rounds.append(d)
            elif raw.startswith("CHECK "):
                checks.append({"session": session, "line": raw})

    with (OUT_ROOT / "fin_results.jsonl").open("w") as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")
    with (OUT_ROOT / "fin_rounds.jsonl").open("w") as f:
        for d in rounds:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")
    with (OUT_ROOT / "fin_checks.jsonl").open("w") as f:
        for d in checks:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")

    measured = [r for r in rows if not r.get("skipped")]
    by_key = defaultdict(list)
    for r in measured:
        key = (r["M"], r["N"], r["K"], r["variant"])
        by_key[key].append(r)

    # Per-round dispersion from the raw ROUND records.
    round_stats = {}
    round_by_key = defaultdict(list)
    for r in rounds:
        round_by_key[(r["M"], r["N"], r["K"], r["variant"], r["session"])].append(r["ns"])
    for key, ns in round_by_key.items():
        med = median(ns)
        round_stats["|".join(map(str, key))] = {
            "rounds": len(ns),
            "min_ns": min(ns),
            "median_ns": med,
            "max_ns": max(ns),
            "range_pct_of_median": 100.0 * (max(ns) - min(ns)) / med,
            "stdev_pct_of_median": 100.0 * statistics.pstdev(ns) / med,
        }

    summary = {"sessions": SESSIONS, "shapes": [], "round_stats": round_stats}
    markdown = []
    markdown.append("# Canonical final benchmark tables\n")
    markdown.append("下表合并值为三个 session 各自 median_ns 的中位数；方括号为三个 session median 的最小–最大范围。\n")

    for shape in SHAPE_ORDER:
        m, n, k = shape
        shape_rows = {v: by_key.get((m, n, k, v), []) for v in VARIANT_ORDER}
        official_rows = shape_rows["official"]
        if not official_rows:
            continue
        off_med_ns = median([r["median_ns"] for r in official_rows])
        off_gops = 2.0 * m * n * k / off_med_ns
        shape_summary = {"M": m, "N": n, "K": k, "variants": {}}

        markdown.append(f"\n## {m}×{n}×{k}\n")
        markdown.append(
            "| Variant | s1 ns / GOPS / rel | s2 ns / GOPS / rel | s3 ns / GOPS / rel | "
            "merged median ns [min–max] | merged GOPS [min–max] | merged rel | ≥+10% | pass | "
            "bytes | GB/s | %51.2 | 算术强度（FLOP/Byte） | pack_ns |"
        )
        markdown.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for variant in VARIANT_ORDER:
            rs = shape_rows[variant]
            if not rs:
                # Skipped RESULT rows are still in `rows`; find reason.
                skip = next(
                    (x for x in rows if x["M"] == m and x["N"] == n and x["K"] == k
                     and x["variant"] == variant and x.get("skipped")),
                    None,
                )
                reason = skip.get("skip_reason", "unsupported") if skip else "no data"
                markdown.append(f"| `{variant}` | skipped: {reason} | | | | | | | | | | | | |")
                shape_summary["variants"][variant] = {"skipped": True, "reason": reason}
                continue

            ns_vals = [r["median_ns"] for r in rs]
            gops_vals = [r["gops"] for r in rs]
            merged_ns = median(ns_vals)
            merged_gops = 2.0 * m * n * k / merged_ns
            if variant == "official":
                merged_rel = 0.0
                threshold = "baseline"
            else:
                merged_rel = 100.0 * (merged_gops / off_gops - 1.0)
                all_session_pass = all(
                    100.0 * (r["gops"] / official_rows[i]["gops"] - 1.0) >= 10.0
                    for i, r in enumerate(rs)
                )
                threshold = "yes" if merged_rel >= 10.0 and all_session_pass else (
                    "median-only" if merged_rel >= 10.0 else "no"
                )
            bytes_v = rs[0]["bytes"]
            bw = bytes_v / merged_ns
            bw_pct = bw / 51.2 * 100.0
            ai = rs[0]["ai"]
            pack = median([r.get("pack_ns") or 0.0 for r in rs])

            session_cells = []
            for i, sess in enumerate(SESSIONS):
                r = next((x for x in rs if x["session"] == sess), None)
                if r is None:
                    session_cells.append("—")
                else:
                    rel = 0.0 if variant == "official" else r["rel_pct"]
                    session_cells.append(
                        f"{r['median_ns']:.3f} / {r['gops']:.3f} / {rel:+.1f}%"
                    )

            markdown.append(
                f"| `{variant}` | {session_cells[0]} | {session_cells[1]} | {session_cells[2]} "
                f"| {merged_ns:.3f} [{min(ns_vals):.3f}–{max(ns_vals):.3f}] "
                f"| {merged_gops:.3f} [{min(gops_vals):.3f}–{max(gops_vals):.3f}] "
                f"| {merged_rel:+.2f}% | {threshold} | {'true' if all(r.get('pass') for r in rs) else 'false'} "
                f"| {bytes_v} | {bw:.3f} | {bw_pct:.2f}% "
                f"| {ai:.3f} | {pack:.1f} |"
            )
            shape_summary["variants"][variant] = {
                "session_median_ns": ns_vals,
                "session_gops": gops_vals,
                "merged_median_ns": merged_ns,
                "ns_range": [min(ns_vals), max(ns_vals)],
                "merged_gops": merged_gops,
                "gops_range": [min(gops_vals), max(gops_vals)],
                "merged_rel_pct": merged_rel,
                "threshold": threshold,
                "bytes": bytes_v,
                "bw_gbs": bw,
                "bw_pct": bw_pct,
                "ai": ai,
                "arith_intensity": ai,
                "pack_ns": pack,
                "pass": all(r.get("pass") for r in rs),
                "max_abs_scalar": max(r["max_abs_scalar"] for r in rs),
                "max_abs_official": max(r["max_abs_official"] for r in rs),
                "exact_diff_scalar": rs[0]["exact_diff_scalar"],
                "exact_diff_official": rs[0]["exact_diff_official"],
                "exact_equal_official": rs[0]["exact_equal_official"],
            }
        summary["shapes"].append({"M": m, "N": n, "K": k, **shape_summary})

    (OUT_ROOT / "fin_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (OUT_ROOT / "fin_tables_generated.md").write_text("\n".join(markdown) + "\n")

    # Console compact verification.
    for sh in summary["shapes"]:
        print(f"{sh['M']}x{sh['N']}x{sh['K']}")
        for v, d in sh["variants"].items():
            if d.get("skipped"):
                print(f"  {v:10s} SKIP {d['reason']}")
            else:
                print(
                    f"  {v:10s} ns={d['merged_median_ns']:.3f} "
                    f"gops={d['merged_gops']:.3f} rel={d['merged_rel_pct']:+.2f}% "
                    f"pass={d['pass']} threshold={d['threshold']}"
                )


if __name__ == "__main__":
    main()
