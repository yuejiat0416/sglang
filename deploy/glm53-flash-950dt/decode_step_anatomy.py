#!/usr/bin/env python3
"""从 msprof trace_view.json 提取单步 decode 时间线并画 ASCII 甘特 + 分类汇总.

用法:
  python3 decode_step_anatomy.py <trace_view.json> [step_index]

输出:
  1. CPU 侧三阶段 (draft / verify / draft_extend / 调度间隙) 时长
  2. HW 计算流 (Stream 183) 每阶段 busy / idle
  3. 每阶段 >300us 的空泡及其前后 kernel
  4. draft 阶段 init_forward_metadata_out_graph 调用树 (>=1ms)
"""
import json, sys, collections

f = sys.argv[1]; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 22
d = json.load(open(f))
CPU = d[0]["pid"]
HW = max((e["pid"] for e in d if e.get("ph") == "X" and e.get("cat") is None), default=None)
# 找 Ascend Hardware pid: 有 thread_name == 'Stream *' 的进程
meta = {}
for m in d:
    if m.get("ph") == "M" and m.get("name") == "thread_name": meta[(m["pid"], m["tid"])] = m["args"].get("name")
HW = next(p for (p, t), n in meta.items() if n and n.startswith("Stream"))
COMP_TID = next(t for (p, t), n in meta.items() if p == HW and n == "Stream 183")

pf = [e for e in d if e.get("ph") == "X" and e.get("cat") == "python_function" and e["pid"] == CPU and e["tid"] == CPU]
comp = sorted([e for e in d if e.get("ph") == "X" and e["pid"] == HW and e["tid"] == COMP_TID
               and not e["name"].startswith(("EVENT", "NOTIFY"))], key=lambda e: float(e["ts"]))
dr = sorted([e for e in pf if "eagle_worker_v2.py(752): draft" in e["name"]], key=lambda e: float(e["ts"]))
ve = sorted([e for e in pf if "eagle_worker_v2.py(2287): verify" in e["name"]], key=lambda e: float(e["ts"]))
de = sorted([e for e in pf if "eagle_worker_v2.py(1381): _draft_extend_for_decode" in e["name"]], key=lambda e: float(e["ts"]))

a = float(dr[STEP]["ts"]); b = float(dr[STEP + 1]["ts"])
print(f"step#{STEP}: period {(b-a)/1000:.1f}ms\n")

def phase(name, s, e):
    s, e = float(s), float(e)
    seg = [x for x in comp if s <= float(x["ts"]) < e]
    busy = sum(x["dur"] for x in seg)
    print(f"[{name:<13}] {(e-s)/1000:6.1f}ms | HW busy {busy/1000:5.1f}ms ({busy/(e-s)*100:3.0f}%) idle {((e-s)-busy)/1000:5.1f}ms")
    gaps = []; prev = None
    for x in seg:
        t = float(x["ts"])
        if prev and t - prev[1] > 300: gaps.append((t - prev[1], prev[1] - s, t - s, prev[0][:34], x["name"][:34]))
        prev = (x["name"], t + x["dur"])
    for g, f0, f1, pn, nn in gaps:
        print(f"     bubble {g/1000:5.2f}ms  +{f0/1000:5.1f} → +{f1/1000:5.1f}ms  {pn} → {nn}")
    return seg

phase("draft", a, a + dr[STEP]["dur"])
phase("verify", ve[STEP]["ts"], float(ve[STEP]["ts"]) + ve[STEP]["dur"])
phase("draft_extend", de[STEP]["ts"], float(de[STEP]["ts"]) + de[STEP]["dur"])
phase("sched_gap", float(de[STEP]["ts"]) + de[STEP]["dur"], b)

print("\n--- draft 阶段 >=1ms 调用树 ---")
big = sorted([e for e in pf if a <= float(e["ts"]) < a + dr[STEP]["dur"] and e["dur"] >= 1000], key=lambda e: (float(e["ts"]), -e["dur"]))
stack = []
for e in big:
    s = float(e["ts"]); en = s + e["dur"]
    while stack and not (stack[-1][0] <= s and stack[-1][1] >= en): stack.pop()
    print(f"{'  '*len(stack)}+{(s-a)/1000:5.1f}ms {e['dur']/1000:5.1f}ms  {e['name'][-72:]}")
    stack.append((s, en))

print("\n--- 本步 device→host 同步 ---")
keys = ("<built-in method floor_divide", "<built-in method to of Tensor", "<built-in method int of Tensor", "<built-in method item of Tensor")
agg = collections.defaultdict(lambda: [0, 0.0])
for e in pf:
    if a <= float(e["ts"]) < b:
        for k in keys:
            if k in e["name"]: agg[k][0] += 1; agg[k][1] += e["dur"]; break
for k, (c, t) in agg.items(): print(f"  {c:>3}x {t/1000:5.2f}ms  {k.replace('<built-in method ', '')}")
