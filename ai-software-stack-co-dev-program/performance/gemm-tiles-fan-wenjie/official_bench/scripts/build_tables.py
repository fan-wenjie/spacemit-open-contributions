#!/usr/bin/env python3
import json, csv, pathlib, sys
W=pathlib.Path(__file__).resolve().parents[1]
s=json.loads((W/'results/summary.json').read_text())
R=s['results']
for dtype in ['fp16','fp32']:
    rows=[]
    for r in R:
        if r['dtype']!=dtype: continue
        for ps in r['per_session']:
            rows.append(dict(dtype=dtype,M=r['M'],N=r['N'],K=r['K'],epilogue=r['epilogue'],impl=r['impl'],
                             official_or_self='self' if r['impl'].startswith('self') else 'official',
                             MB=r['config'].get('MB'),NB=r['config'].get('NB'),KB=r['config'].get('KB'),
                             AInTCM=r['config'].get('AInTCM'),BInTCM=r['config'].get('BInTCM'),
                             session=ps['session'],time_ns=ps['time_ns'],cpu_ns=ps['cpu_ns'],iters=ps['iters'],
                             gops_calc=f"{ps['gops']:.6f}"))
    rows.sort(key=lambda x:(x['M'],x['N'],x['K'],x['epilogue'],x['impl'],x['session']))
    with open(W/f'results/{dtype}_results.csv','w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=['dtype','M','N','K','epilogue','impl','official_or_self','MB','NB','KB','AInTCM','BInTCM','session','time_ns','cpu_ns','iters','gops_calc'])
        w.writeheader(); w.writerows(rows)
with open(W/'results/verify.csv','w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['dtype','variant','M','N','K','epilogue','status','bad','max_abs','exact_bits_sample','count'])
    w.writeheader()
    for v in sorted(s['verify'], key=lambda v:(v['dtype'],v['M'],v['N'],v['K'],v['variant'],v['epilogue'])):
        w.writerow(dict(dtype=v['dtype'],variant=v['variant'],M=v['M'],N=v['N'],K=v['K'],epilogue=v['epilogue'],
                        status=v['status'],bad=';'.join(v['bad']),max_abs=';'.join(v['max_abs']),
                        exact_bits_sample=';'.join(v.get('exact_bits_sample',[])),count=v['count']))

idx={(r['dtype'],r['M'],r['N'],r['K'],r['epilogue'],r['impl']):r for r in R}
def fmt_us(r): return f"{r['median_time_ns']/1e3:.3f}"
def get(dtype,M,N,K,epi,impl): return idx.get((dtype,M,N,K,epi,impl))

lines=[]
lines.append('# fp16 官方 benchmark 结果（bench_mmt4d_f16f16.cc，官方 4 形状 × 2 epilogue）\n')
lines.append('说明：单轮完整运行（1 个 session，112 用例，同进程同官方 harness/输入/TCM 语义）；GOPS = 2*M*N*K / real_time_ns。')
lines.append('`official_scalar`/`official_ime2` 为官方原有用例；`self_*` 为本轮接入用例。\n')
fp16_order=[(8,8,128),(784,512,128),(208,128,1152),(1472,64,256)]
shapes=[x for x in fp16_order if any(r['dtype']=='fp16' and (r['M'],r['N'],r['K'])==x for r in R)]
for epi in ['ADD_BIAS_MINMAXCLIP','HP_ADD_BIAS_MINMAXCLIP']:
    lines.append(f'## epilogue: {epi}\n')
    lines.append('| 形状 M×N×K | A/B in TCM | official_scalar us / GOPS | official_ime2 us / GOPS | self_wide4 us / GOPS | self_v1 us / GOPS | self_s8c4 us / GOPS | wide4 / ime2 | v1 / ime2 |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for M,N,K in shapes:
        cfg=get('fp16',M,N,K,epi,'official_ime2')['config']
        def cell(impl):
            r=get('fp16',M,N,K,epi,impl)
            return f"{fmt_us(r)} / {r['median_gops']:.3f}" if r else '—'
        def ratio(impl):
            a=get('fp16',M,N,K,epi,impl); b=get('fp16',M,N,K,epi,'official_ime2')
            return f"{a['median_gops']/b['median_gops']:.3f}×" if a and b else '—'
        lines.append(f"| {M}×{N}×{K} | {int(cfg['AInTCM'])}/{int(cfg['BInTCM'])} | {cell('official_scalar')} | {cell('official_ime2')} | {cell('self_wide4')} | {cell('self_v1')} | {cell('self_s8c4')} | {ratio('self_wide4')} | {ratio('self_v1')} |")
    lines.append('')
(W/'results/fp16_summary.md').write_text('\n'.join(lines)+'\n')

lines=[]
lines.append('# fp32 官方 benchmark 结果（bench_mmt4d_transb.cc，官方 26 形状全量）\n')
lines.append('说明：固定 8×16×8 配置、官方 blocked 8×16 输出；单轮完整运行（1 个 session）同轮官方与自研对比；GOPS = 2*M*N*K / real_time_ns。')
lines.append('`official_scalar`/`official_rvv` 为官方原有用例（应用最小 `rhs_stride[0]: nc*nb*kb -> kc*nb*kb` 越界 bugfix 后）；`self_fp32` 为本轮接入用例。\n')
lines.append('| # | M | N | K | 自研路径 | official_scalar us / GOPS | official_rvv us / GOPS | self_fp32 us / GOPS | 相对 official_rvv | 相对 official_scalar |')
lines.append('| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |')
f32_order=[(8,16,128),(8,16,256),(8,16,384),(8,16,512),(8,128,128),(8,256,128),(8,384,128),(8,512,128),(8,640,128),(8,768,128),(8,896,128),(8,1024,128),(8,64,256),(8,128,256),(8,256,256),(8,384,256),(8,512,256),(1024,1024,128),(1024,1024,256),(1024,1024,512),(1024,1024,1024),(512,2048,128),(512,2048,256),(512,2048,512),(512,2048,1024),(256,2048,2048)]
f32shapes=[x for x in f32_order if any(r['dtype']=='fp32' and (r['M'],r['N'],r['K'])==x for r in R)]
for i,(M,N,K) in enumerate(f32shapes,1):
    def cell(impl):
        r=get('fp32',M,N,K,'ADD_BIAS_MINMAXCLIP',impl)
        return f"{fmt_us(r)} / {r['median_gops']:.3f}" if r else '—'
    rs=get('fp32',M,N,K,'ADD_BIAS_MINMAXCLIP','official_scalar'); rv=get('fp32',M,N,K,'ADD_BIAS_MINMAXCLIP','official_rvv'); sf=get('fp32',M,N,K,'ADD_BIAS_MINMAXCLIP','self_fp32')
    variant='f32s_small' if N==16 else 'lm2c_blocked'
    lines.append(f"| {i} | {M} | {N} | {K} | {variant} | {cell('official_scalar')} | {cell('official_rvv')} | {cell('self_fp32')} | {sf['median_gops']/rv['median_gops']:.2f}× | {sf['median_gops']/rs['median_gops']:.2f}× |")
lines.append('')
(W/'results/fp32_summary.md').write_text('\n'.join(lines)+'\n')
for dtype in ['fp16','fp32']:
    lines=[r for r in R if r['dtype']==dtype]
    print(dtype, 'rows', len(lines), 'verify', sum(1 for v in s['verify'] if v['dtype']==dtype), 'allPASS', all(v['status']=='PASS' for v in s['verify'] if v['dtype']==dtype))
print('wrote CSVs and summaries')
