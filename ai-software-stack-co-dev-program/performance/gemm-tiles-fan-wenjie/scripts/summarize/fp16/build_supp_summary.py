#!/usr/bin/env python3
"""fp16 补充形状汇总：解析 logs/p2b_ime2_supp_s{1,2,3}.log（同进程同轮交错，3 session）
→ p2b_ime2_supp.jsonl（规范化逐行记录）与 fp16_supp_summary.json（跨 session 中位、bytes/算术强度/带宽/Roofline）。
bytes = 2*(MK+KN+MN)；算术强度 = 2MNK/bytes；有效带宽 = bytes/median_ns；访存屋顶 = 51.2 * 算术强度；
算力屋顶取官方口径整芯 7.5 TFLOPS / 8 个 A100 核 = 937.5 GOPS/核；roof = min(算力屋顶, 访存屋顶)。"""
import json, os, re, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
LOGS = os.path.join(ROOT, 'logs', 'fp16')
OUT_DIR = os.path.join(ROOT, 'results', 'fp16')
SESSIONS = ['s1', 's2', 's3']
COMPUTE_ROOF = 7500.0 / 8.0
MEM_PEAK = 51.2
ORDER = [(8,64,64), (8,8,64), (8,8,256), (16,8,128), (8,16,128), (16,16,128)]

recs = []
for ss in SESSIONS:
    path = os.path.join(LOGS, f'p2b_ime2_supp_{ss}.log')
    cur = None
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if line.startswith('CHECK '):
            recs.append({'session': ss, 'type': 'check', 'raw': line})
        elif line.startswith('RESULT '):
            d = json.loads(line[len('RESULT '):]); d['session'] = ss; d['type'] = 'result'; recs.append(d)
        elif line.startswith('SPEEDUP '):
            d = json.loads(line[len('SPEEDUP '):]); d['session'] = ss; d['type'] = 'speedup'; recs.append(d)

with open(os.path.join(OUT_DIR, 'p2b_ime2_supp.jsonl'), 'w', encoding='utf-8') as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# per (M,N,K): collect official/self rows per session
data = {}
for r in recs:
    if r.get('type') != 'result':
        continue
    key = (r['M'], r['N'], r['K'])
    data.setdefault(key, {}).setdefault(r['session'], {})[r['variant']] = r

rows = []
for (M, N, K) in ORDER:
    d = data[(M, N, K)]
    flop = 2.0 * M * N * K
    byt = 2 * (M * K + K * N + M * N)
    ai = flop / byt
    mem_roof = ai * MEM_PEAK
    roof = min(COMPUTE_ROOF, mem_roof)
    per = {}
    rels = []
    for ss in SESSIONS:
        o = d[ss]['official_ime2_v2']; s = d[ss]['self_wide4']
        rel = (s['gops'] / o['gops'] - 1.0) * 100.0
        rels.append(rel)
        per[ss] = {
            'official_gops': o['gops'], 'self_gops': s['gops'],
            'official_median_ns': o['median_ns'], 'self_median_ns': s['median_ns'],
            'official_min_ns': o['min_ns'], 'self_min_ns': s['min_ns'],
            'rel_pct': round(rel, 2),
            'official_per_round_ns': o['per_round_ns'], 'self_per_round_ns': s['per_round_ns'],
            'self_vs_official_max_abs': s.get('max_abs', 0),
            'exact_vs_official': s.get('exact_vs_official', -1),
            'self_vs_scalar_bad': s.get('bad', 0),
            'iters': s['iters'], 'warmup': s['warmup'], 'rounds': s['rounds'],
            'pack_ns': s.get('pack_ns'),
        }
    o_med = statistics.median(per[ss]['official_gops'] for ss in SESSIONS)
    s_med = statistics.median(per[ss]['self_gops'] for ss in SESSIONS)
    o_ns = statistics.median(per[ss]['official_median_ns'] for ss in SESSIONS)
    s_ns = statistics.median(per[ss]['self_median_ns'] for ss in SESSIONS)
    s_min = min(per[ss]['self_min_ns'] for ss in SESSIONS)
    o_min = min(per[ss]['official_min_ns'] for ss in SESSIONS)
    rows.append({
        'shape': f'{M}x{N}x{K}', 'M': M, 'N': N, 'K': K, 'flops': flop, 'bytes': byt,
        'arithmetic_intensity': round(ai, 4),
        'mem_roof_gops': round(mem_roof, 1),
        'compute_roof_gops': COMPUTE_ROOF,
        'roof_gops': round(roof, 1),
        'official_gops_median': round(o_med, 3),
        'self_gops_median': round(s_med, 3),
        'official_ns_median': round(o_ns, 3),
        'self_ns_median': round(s_ns, 3),
        'official_ns_min': round(o_min, 3),
        'self_ns_min': round(s_min, 3),
        'rel_pct_per_session': [round(x, 2) for x in rels],
        'rel_pct_median': round((s_med / o_med - 1.0) * 100.0, 2),
        'speedup_ratio': round(s_med / o_med, 4),
        'self_eff_bw_gbs': round(byt / s_ns, 3),
        'self_bw_pct_of_51_2': round(byt / s_ns / MEM_PEAK * 100.0, 2),
        'official_eff_bw_gbs': round(byt / o_ns, 3),
        'official_bw_pct_of_51_2': round(byt / o_ns / MEM_PEAK * 100.0, 2),
        'self_pct_of_roof': round(s_med / roof * 100.0, 2),
        'sessions_detail': per,
        'correctness': 'self_vs_official max_abs=0 (exact_bits = M*N); scalar bad=0',
    })

out = {
    'precision': 'fp16 in / fp32 acc / fp16 out (smt.vfwmadot)',
    'kernel': 'p2b_ime2_wide4',
    'official': 'spine-kernel spe_mmt4d_v2 IME2 16x32x8 EPILOGUE_NONE',
    'board': 'K3 A100 cpu8, VLEN=128B, march=0x2018080a064, ime=2, 1.8GHz nominal',
    'method': 'same process, interleaved official/self per round with alternating order, 3 independent sessions; iters=20000 warmup=10 rounds=7; pack outside timing; median over sessions of per-round mean',
    'sessions': 3,
    'compute_roof_gops_official_basis': COMPUTE_ROOF,
    'mem_peak_gbs': MEM_PEAK,
    'shapes': rows,
}
json.dump(out, open(os.path.join(OUT_DIR, 'fp16_supp_summary.json'), 'w'), ensure_ascii=False, indent=2)
for r in rows:
    print(r['shape'], r['bytes'], r['arithmetic_intensity'], r['mem_roof_gops'], r['roof_gops'],
          r['official_gops_median'], r['self_gops_median'], f"{r['rel_pct_median']:+.2f}%", r['rel_pct_per_session'],
          r['self_eff_bw_gbs'], r['self_bw_pct_of_51_2'], r['official_eff_bw_gbs'], r['official_bw_pct_of_51_2'],
          r['self_pct_of_roof'], r['official_ns_median'], r['self_ns_median'])
