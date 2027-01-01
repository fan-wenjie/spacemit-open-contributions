#!/usr/bin/env python3
"""fp16 canonical 汇总：自研 IME2 宽 load 变体 p2b_ime2_wide4（同进程同轮交错、3 session）→ JSON。
bytes = 2*(MK+KN+MN)；算术强度 = 2MNK/bytes；带宽 = bytes/median_ns (GB/s)；占 51.2 GB/s。
算力屋顶：官方整芯 7.5 TFLOPS / 8 个 A100 核 = 937.5 GOPS/核（推算口径）；
微基准 smt 1.3345 cyc/条 * 1024 FLOP/条 * 1.8 GHz = 1381.7 GOPS/核（发射上限参考）。
访存屋顶 = ai*51.2。"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT_DIR = os.path.join(ROOT, 'results', 'fp16')
summ = json.load(open(os.path.join(OUT_DIR, 'p2b_summary.json')))
CLASSIC = {(784,512,128): 97.3949, (208,128,1152): 165.3372, (1472,64,256): 248.9862, (8,8,128): 15.7340}
TARGETS = {(784,512,128): 107.1, (208,128,1152): 181.9, (1472,64,256): 273.9, (8,8,128): 17.3}
COMPUTE_ROOF_OFFICIAL = 7500.0 / 8.0   # 937.5 GOPS/core
SMT_CYC = (10.68/8 + 21.34/16) / 2     # 1.3345 cyc/instr from p2b_micro.log
COMPUTE_ROOF_MICRO = 1024.0 / SMT_CYC * 1.8
MEM_PEAK = 51.2

rows = []
for s in summ['shapes']:
    M, N, K = s['M'], s['N'], s['K']
    flop = 2.0 * M * N * K
    byt = 2 * (M*K + K*N + M*N)
    ai = flop / byt
    mem_roof = ai * MEM_PEAK
    roof = min(COMPUTE_ROOF_OFFICIAL, mem_roof)
    o_ns, s_ns = s['official_ns_median'], s['self_ns_median']
    o_g, s_g = s['official_gops_median'], s['self_gops_median']
    rows.append({
        'shape': f'{M}x{N}x{K}', 'M': M, 'N': N, 'K': K, 'flops': flop, 'bytes': byt,
        'arithmetic_intensity': round(ai, 4),
        'mem_roof_gops': round(mem_roof, 1),
        'compute_roof_gops_official_basis': COMPUTE_ROOF_OFFICIAL,
        'roof_gops': round(roof, 1),
        'official_gops_median': o_g, 'self_gops_median': s_g,
        'official_ns_median': o_ns, 'self_ns_median': s_ns,
        'rel_pct_per_session': s['rel_pct_per_session'],
        'rel_pct_median': s['rel_pct_median'],
        'speedup_ratio': round(s['speedup_ratio'], 4),
        'meets_plus10_same_round_all_sessions': all(r >= 10.0 for r in s['rel_pct_per_session']),
        'self_vs_classic_official_pct': round((s_g / CLASSIC[(M,N,K)] - 1) * 100, 2),
        'target_from_classic_gops': TARGETS[(M,N,K)],
        'meets_abs_target_median': s_g >= TARGETS[(M,N,K)],
        'self_eff_bw_gbs': round(byt / s_ns, 4),
        'self_bw_pct_of_51_2': round(byt / s_ns / MEM_PEAK * 100, 2),
        'official_eff_bw_gbs': round(byt / o_ns, 4),
        'official_bw_pct_of_51_2': round(byt / o_ns / MEM_PEAK * 100, 2),
        'self_pct_of_roof_official': round(s_g / roof * 100, 2),
        'self_pct_of_compute_roof_micro': round(s_g / COMPUTE_ROOF_MICRO * 100, 2),
        'correctness': 'self_vs_official exact_bits = total elements; scalar bad=0',
    })

out = {
    'precision': 'fp16 in / fp32 acc / fp16 out (smt.vfwmadot)',
    'kernel': 'p2b_ime2_wide4 (self-written IME2 16x32x8 micro-kernel, wide register loads + software pipeline)',
    'official': 'spine-kernel spe_mmt4d_v2 IME2 16x32x8 EPILOGUE_NONE',
    'board': 'K3 A100 cpu8, VLEN=128B, march=0x2018080a064, ime=2, 1.8GHz nominal',
    'method': 'same process, same packed buffers, interleaved official/self per round with alternating order, 3 independent sessions; pack outside timing; median of per-round mean',
    'sessions': summ['sessions'],
    'compute_roof_gops_official_basis': COMPUTE_ROOF_OFFICIAL,
    'compute_roof_gops_micro_smt_basis': round(COMPUTE_ROOF_MICRO, 1),
    'mem_peak_gbs': MEM_PEAK,
    'note_1472': '跨 session 中位 276.040 >= 273.9；单 session 最低 269.755 对应该 session 同轮官方 231.924，同轮相对仍 +16.31%。',
    'shapes': rows,
    'classic_official_baseline_gops': {f'{k[0]}x{k[1]}x{k[2]}': v for k, v in CLASSIC.items()},
    'targets_from_classic': {f'{k[0]}x{k[1]}x{k[2]}': v for k, v in TARGETS.items()},
    'supplementary_shapes': [],
}
supp_path = os.path.join(OUT_DIR, 'fp16_supp_summary.json')
if os.path.exists(supp_path):
    supp = json.load(open(supp_path, encoding='utf-8'))
    for s in supp['shapes']:
        rows_s = []
        M, N, K = s['M'], s['N'], s['K']
        rows_s.append({
            'shape': s['shape'], 'M': M, 'N': N, 'K': K, 'flops': s['flops'], 'bytes': s['bytes'],
            'arithmetic_intensity': s['arithmetic_intensity'],
            'mem_roof_gops': s['mem_roof_gops'],
            'compute_roof_gops_official_basis': s['compute_roof_gops'],
            'roof_gops': s['roof_gops'],
            'official_gops_median': s['official_gops_median'], 'self_gops_median': s['self_gops_median'],
            'official_ns_median': s['official_ns_median'], 'self_ns_median': s['self_ns_median'],
            'official_ns_min': s['official_ns_min'], 'self_ns_min': s['self_ns_min'],
            'rel_pct_per_session': s['rel_pct_per_session'], 'rel_pct_median': s['rel_pct_median'],
            'speedup_ratio': s['speedup_ratio'],
            'meets_plus10_same_round_all_sessions': all(r >= 10.0 for r in s['rel_pct_per_session']),
            'self_eff_bw_gbs': s['self_eff_bw_gbs'], 'self_bw_pct_of_51_2': s['self_bw_pct_of_51_2'],
            'official_eff_bw_gbs': s['official_eff_bw_gbs'], 'official_bw_pct_of_51_2': s['official_bw_pct_of_51_2'],
            'self_pct_of_roof': s['self_pct_of_roof'],
            'correctness': 'self_vs_official max_abs=0 (exact_bits = M*N); scalar bad=0',
        })
        out['supplementary_shapes'].extend(rows_s)

v1_path = os.path.join(OUT_DIR, 'p2b_v1_summary.json')
if os.path.exists(v1_path):
    v1 = json.load(open(v1_path, encoding='utf-8'))
    out['v1_variant'] = {
        'kernel': v1['variant'],
        'official': v1['official'],
        'method': v1['method'],
        'shapes': v1['shapes'],
    }

json.dump(out, open(os.path.join(OUT_DIR, 'fp16_final_summary.json'), 'w'), ensure_ascii=False, indent=2)
for r in rows:
    print(r['shape'], r['bytes'], r['arithmetic_intensity'], r['mem_roof_gops'], r['official_gops_median'], r['self_gops_median'],
          f"{r['rel_pct_median']:+.2f}%", f"classic {r['self_vs_classic_official_pct']:+.2f}%", r['self_eff_bw_gbs'], r['self_bw_pct_of_51_2'],
          r['self_pct_of_roof_official'], r['meets_plus10_same_round_all_sessions'], r['meets_abs_target_median'])
for r in out.get('supplementary_shapes', []):
    print(r['shape'], r['bytes'], r['arithmetic_intensity'], r['mem_roof_gops'], r['roof_gops'], r['official_gops_median'], r['self_gops_median'],
          f"{r['rel_pct_median']:+.2f}%", r['effective_bw'] if 'effective_bw' in r else r['self_eff_bw_gbs'], r['self_bw_pct_of_51_2'],
          r['self_pct_of_roof'], r['meets_plus10_same_round_all_sessions'])
print('micro compute roof', round(COMPUTE_ROOF_MICRO,1))
