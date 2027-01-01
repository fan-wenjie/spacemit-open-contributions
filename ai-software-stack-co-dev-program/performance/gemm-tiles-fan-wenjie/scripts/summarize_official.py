#!/usr/bin/env python3
import re, json, statistics, sys, pathlib

UNIT = {'ns': 1.0, 'us': 1e3, 'ms': 1e6, 's': 1e9}
RES_RE = re.compile(r'^(bench_mmt4d.*?)\s+([0-9.]+)\s+(ns|us|ms|s)\s+([0-9.]+)\s+(ns|us|ms|s)\s+(\d+)\s+GOPS=(\S+)')
VERIFY_RE = re.compile(r'^SELF_VERIFY\s+(\w+)\s+variant=(\w+)\s+M=(\d+)\s+N=(\d+)\s+K=(\d+)\s+epilogue=(\w+)\s+(.*)$')

def parse_kv(s):
    d={}
    for m in re.finditer(r'(\w+)=([^\s]+)', s):
        d[m.group(1)] = m.group(2)
    return d

def parse_line(name, time_ns, cpu_ns, iters):
    def get_args(name):
        d={}
        for m in re.finditer(r'(M|N|K|MB|NB|KB|AInTCM|BInTCM):([0-9]+)', name):
            d[m.group(1)] = int(m.group(2))
        return d
    a = get_args(name)
    M,N,K = a.get('M'), a.get('N'), a.get('K')
    if M is None: raise ValueError('no M: '+name)
    ops = 2 * M * N * K
    gops = ops / time_ns
    rec = dict(name=name, M=M, N=N, K=K, iters=iters, time_ns=time_ns,
               cpu_ns=cpu_ns, gops_calc=gops)
    if name.startswith('bench_mmt4d<'):
        backend = name.split('<',1)[1].split(',',1)[0]
        epi = 'HP_ADD_BIAS_MINMAXCLIP' if 'EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP' in name else 'ADD_BIAS_MINMAXCLIP'
        rec.update(dtype='fp16', impl='official_'+backend.lower().replace('backend',''), epilogue=epi,
                   config={k:a[k] for k in ['MB','NB','KB','AInTCM','BInTCM']})
    elif name.startswith('bench_mmt4d_self_'):
        m = re.match(r'bench_mmt4d_self_(wide4|v1|s8c4)_(bias|hp_bias)', name)
        variant, ep = m.group(1), m.group(2)
        epi = 'HP_ADD_BIAS_MINMAXCLIP' if ep == 'hp_bias' else 'ADD_BIAS_MINMAXCLIP'
        rec.update(dtype='fp16', impl='self_'+variant, epilogue=epi,
                   config={k:a[k] for k in ['MB','NB','KB','AInTCM','BInTCM']})
    elif name.startswith('bench_mmt4d_transb_f32_m8n16k128_self'):
        rec.update(dtype='fp32', impl='self_fp32', epilogue='ADD_BIAS_MINMAXCLIP', config={})
    elif name.startswith('bench_mmt4d_transb_f32_m8n16k128<'):
        backend = name.split('<',1)[1].split('>',1)[0]
        rec.update(dtype='fp32', impl='official_'+backend.lower().replace('backend',''), epilogue='ADD_BIAS_MINMAXCLIP', config={})
    else:
        return None
    # canonical key
    cfg = rec.get('config', {})
    rec['key'] = f"{rec['dtype']}|{rec['M']}x{rec['N']}x{rec['K']}|{rec.get('epilogue')}|{rec['impl']}|" + \
                 ','.join(f"{k}={cfg.get(k)}" for k in ['MB','NB','KB','AInTCM','BInTCM'] if cfg)
    return rec

def parse_log(path):
    rows=[]; ver=[]
    for line in open(path, errors='replace'):
        line=line.rstrip('\n')
        m=RES_RE.match(line)
        if m:
            name, tv, tu, cv, cu, iters, tail = m.groups()
            rec=parse_line(name, float(tv)*UNIT[tu], float(cv)*UNIT[cu], int(iters))
            if rec:
                rec['counter_raw']=tail
                rows.append(rec)
        m=VERIFY_RE.match(line)
        if m:
            dtype, variant, M,N,K, epi, rest = m.groups()
            kv=parse_kv(rest)
            ver.append(dict(dtype=dtype, variant=variant, M=int(M), N=int(N), K=int(K), epilogue=epi,
                            exact_bits=kv.get('exact_bits'), bad=kv.get('bad'), max_abs=kv.get('max_abs'),
                            status=kv.get('status')))
    return rows, ver

def main(logdir, outdir):
    logdir=pathlib.Path(logdir); outdir=pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    sessions=sorted(logdir.glob('session_*.log'))
    all_rows={}; verify_seen={}; per_session_counts={}
    for p in sessions:
        sname=p.stem
        rows, ver=parse_log(p)
        per_session_counts[sname]=len(rows)
        for r in rows:
            r['session']=sname
            all_rows.setdefault(r['key'], []).append(r)
        for v in ver:
            k=(v['dtype'], v['variant'], v['M'], v['N'], v['K'], v['epilogue'])
            d=verify_seen.setdefault(k, {'count':0,'statuses':set(),'max_abs':set(),'bad':set(),'exact_bits':set(),
                                          'dtype':v['dtype'],'variant':v['variant'],'M':v['M'],'N':v['N'],'K':v['K'],'epilogue':v['epilogue']})
            d['count']+=1; d['statuses'].add(v['status']); d['max_abs'].add(v['max_abs']); d['bad'].add(v['bad']); d['exact_bits'].add(v['exact_bits'])
    # aggregate median
    agg={}
    for k, rs in all_rows.items():
        r0=rs[0]
        med_time=statistics.median([r['time_ns'] for r in rs])
        med_cpu=statistics.median([r['cpu_ns'] for r in rs])
        med_gops=statistics.median([r['gops_calc'] for r in rs])
        agg[k]=dict(dtype=r0['dtype'], M=r0['M'], N=r0['N'], K=r0['K'], epilogue=r0['epilogue'], impl=r0['impl'],
                    config=r0.get('config',{}), sessions=len(rs),
                    median_time_ns=med_time, median_cpu_ns=med_cpu, median_gops=med_gops,
                    per_session=[dict(session=r['session'], time_ns=r['time_ns'], cpu_ns=r['cpu_ns'], gops=r['gops_calc'], iters=r['iters']) for r in rs])
    ver_out=[]
    for k,d in sorted(verify_seen.items(), key=lambda x:(x[0][0],x[0][1],x[0][2],x[0][3],x[0][4],x[0][5])):
        ver_out.append(dict(dtype=d['dtype'], variant=d['variant'], M=d['M'], N=d['N'], K=d['K'], epilogue=d['epilogue'],
                            status='PASS' if d['statuses']=={'PASS'} else 'FAIL', count=d['count'],
                            bad=sorted(d['bad']), max_abs=sorted(d['max_abs']), exact_bits_sample=sorted(d['exact_bits'])[:1]))
    summary=dict(logdir=str(logdir), sessions=[p.stem for p in sessions], per_session_counts=per_session_counts,
                 results=list(agg.values()), verify=ver_out)
    (outdir/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print('sessions:', per_session_counts)
    print('unique result keys:', len(agg), 'expected 112')
    print('verify configs:', len(ver_out), 'expected 44; all PASS:', all(v['status']=='PASS' for v in ver_out))
    # print counts by dtype/impl
    from collections import Counter
    print(Counter((r['dtype'],r['impl'],r['epilogue']) for r in agg.values()))

if __name__=='__main__':
    main(sys.argv[1], sys.argv[2])
