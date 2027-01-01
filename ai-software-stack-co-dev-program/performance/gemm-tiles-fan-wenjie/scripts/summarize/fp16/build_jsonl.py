#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从板端三 session 的 RESULT 行汇总 p2b_ime2_wide4 结果，输出 JSONL 与 pooled 摘要。"""
import json, statistics, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT_DIR = os.path.join(ROOT, 'results', 'fp16')
# 每条: (session, M,N,K, iters,warmup,rounds, pack_ns,
#        off_med,off_min,off_gops,off_pr, self_med,self_min,self_gops,self_pr, exact)
# s1 原始日志在板端被后续 session 覆盖，仅 median/gops 与对拍结论在会话记录中保留；
# min_ns、逐轮数组、精确 pack_ns 不可考，置 None（pack 仅知区间，见 RESULTS.md）。
ROWS = [
 ("s1",784,512,128,30,5,5,None,
  1080061.133,None,95.1432,None,
  726476.400,None,141.4505,None,401408),
 ("s1",208,128,1152,30,5,5,None,
  369816.667,None,165.8706,None,
  162120.833,None,378.3702,None,26624),
 ("s1",1472,64,256,30,5,5,None,
  201063.867,None,239.8964,None,
  155140.267,None,310.9089,None,94208),
 ("s1",8,8,128,20000,10,7,None,
  961.552,None,17.0391,None,
  471.583,None,34.7425,None,64),

 ("s2",784,512,128,30,5,5,6270542.0,
  1037602.767,1017909.700,99.0364,[1017909.700,1031755.533,1039234.733,1037602.767,1038075.000],
  675761.100,653461.133,152.0662,[653461.133,661806.967,676758.333,675761.100,676027.767],401408),
 ("s2",208,128,1152,30,5,5,14616500.0,
  370777.767,369380.567,165.4406,[373341.667,371752.767,370777.767,369422.233,369380.567],
  175580.533,173831.967,349.3650,[173831.967,175984.700,176663.900,175409.700,175580.533],26624),
 ("s2",1472,64,256,30,5,5,14737167.0,
  207975.000,203956.967,231.9245,[203956.967,208216.667,207536.100,207975.000,208497.200],
  178808.333,178455.567,269.7553,[180598.600,179659.733,178808.333,178500.000,178455.567],94208),
 ("s2",8,8,128,20000,10,7,234000.0,
  942.104,897.183,17.3909,[1138.931,1011.406,994.406,942.104,934.785,899.069,897.183],
  460.706,433.929,35.5628,[557.402,545.094,469.738,460.706,445.110,434.142,433.929],64),

 ("s3",784,512,128,30,5,5,6318250.0,
  1036230.567,1029838.900,99.1676,[1029838.900,1036230.567,1035763.867,1037477.800,1038625.000],
  683345.833,676877.800,150.3784,[676877.800,677333.333,684183.333,683345.833,692736.100],401408),
 ("s3",208,128,1152,30,5,5,14606625.0,
  370411.100,369134.733,165.6044,[370758.333,370411.100,370626.400,369380.567,369134.733],
  163136.100,161080.567,376.0155,[161977.767,161080.567,163136.100,163822.233,163302.767],26624),
 ("s3",1472,64,256,30,5,5,14735833.0,
  204968.067,201913.900,235.3269,[201913.900,204683.333,204968.067,204997.233,205180.567],
  174737.500,174101.400,276.0398,[174716.667,175419.433,175152.767,174737.500,174101.400],94208),
 ("s3",8,8,128,20000,10,7,233792.0,
  1009.531,992.315,16.2293,[1167.698,1089.492,1047.748,1009.531,994.783,992.315,994.081],
  510.617,480.848,32.0867,[563.906,563.450,510.965,510.617,496.610,495.731,480.848],64),
]

SCALAR_ABS = {(784,512,128):0.0078125,(208,128,1152):0.015625,
              (1472,64,256):0.0078125,(8,8,128):0.0}

def rec(session, M,N,K, iters,wu,rd, pack, variant, med,mn,gops,pr, exact):
    return {
      "session":session,"variant":variant,"kernel":"p2b_ime2_wide4",
      "order":"mi_outer","M":M,"N":N,"K":K,"dtype":"fp16","epi":"none",
      "pass":True,"bad":0,"max_abs_vs_scalar":SCALAR_ABS[(M,N,K)],
      "self_vs_official_max_abs":0.0,
      "exact_bits_vs_official":exact if variant=="self_wide4" else None,
      "iters":iters,"warmup":wu,"rounds":rd,
      "median_ns":round(med,3),
      "min_ns":(round(mn,3) if mn is not None else None),
      "gops":round(gops,4),
      "pack_ns":pack,
      "pack_ns_note":("s1 精确 pack_ns 随被覆盖日志丢失，仅有区间："
                      "784≈6.27-6.32e6, 208≈14.61-14.66e6, "
                      "1472≈14.65-14.74e6, 8x8≈0.234-0.252e6 ns") if pack is None else None,
      "cpu":8,"march":"0x2018080a064","arch_id":"0xa064",
      "vector_info":128,"ime":2,
      "per_round_ns":([round(x,3) for x in pr] if pr is not None else None),
      "per_round_ns_note":("s1 逐轮数组随被覆盖日志丢失，仅保留中位与 GOPS") if pr is None else None,
    }

lines=[]
for r in ROWS:
    (s,M,N,K,it,wu,rd,pk, om,omn,og,opr, sm,smn,sg,spr,ex)=r
    lines.append(json.dumps(rec(s,M,N,K,it,wu,rd,pk,"official_ime2_v2",om,omn,og,opr,-1),ensure_ascii=False))
    lines.append(json.dumps(rec(s,M,N,K,it,wu,rd,pk,"self_wide4",sm,smn,sg,spr,ex),ensure_ascii=False))

with open(os.path.join(OUT_DIR, "p2b_ime2.jsonl"),"w",encoding="utf-8") as f:
    f.write("\n".join(lines)+"\n")

# pooled: 跨 session 中位（GOPS 与 ns），以及每 session 相对增益
shapes=[(784,512,128),(208,128,1152),(1472,64,256),(8,8,128)]
summary=[]
for M,N,K in shapes:
    off_g=[]; self_g=[]; off_ns=[]; self_ns=[]; rels=[]
    for r in ROWS:
        if (r[1],r[2],r[3])==(M,N,K):
            off_g.append(r[10]); self_g.append(r[14])
            off_ns.append(r[8]); self_ns.append(r[12])
            rels.append((r[14]/r[10]-1)*100)
    og=statistics.median(off_g); sg=statistics.median(self_g)
    on=statistics.median(off_ns); sn=statistics.median(self_ns)
    summary.append({
      "M":M,"N":N,"K":K,
      "official_gops_per_session":[round(x,3) for x in off_g],
      "self_gops_per_session":[round(x,3) for x in self_g],
      "official_gops_median":round(og,3),
      "self_gops_median":round(sg,3),
      "official_ns_median":round(on,1),"self_ns_median":round(sn,1),
      "rel_pct_per_session":[round(x,2) for x in rels],
      "rel_pct_median":round((sg/og-1)*100,2),
      "speedup_ratio":round(sg/og,4),
      "target_self_gops":{ (784,512,128):107.1,(208,128,1152):181.9,
                           (1472,64,256):273.9,(8,8,128):17.3}[(M,N,K)],
      "meets_plus10": (sg/og-1)>=0.10,
      "meets_abs_target_median": sg>= { (784,512,128):107.1,(208,128,1152):181.9,
                           (1472,64,256):273.9,(8,8,128):17.3}[(M,N,K)],
    })
with open(os.path.join(OUT_DIR, "p2b_summary.json"),"w",encoding="utf-8") as f:
    json.dump({"sessions":3,"note":"同进程 official/self 背靠背交错、轮次顺序交替；pack 计时外；fp16 输入 fp32 累加。",
               "shapes":summary},f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
