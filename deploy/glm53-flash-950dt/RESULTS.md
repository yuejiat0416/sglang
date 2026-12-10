# GLM-5.3-Flash @ 950DT 调优记录

> 口径：全部走 router（192.168.45.96:8001），`--pd-separated`。
> 代码基线：sglang main @ 35aa932；pr2 = main + PR55315(MegaMoE容量) + PR56494(消除MTP prefill D2H)。
> P = TP8 EP8 CP8 chunk40960 max_run32 | D = TP8 EP8 page64 kv fp8_e4m3 NEXTN | mooncake+memfabric(device_urma)

---

## 结果表（gsp 16k→1k 走 router）

| # | 代码 | P moe | D max_run | spec steps/draft | 客户端c | 实际并发 | Median TPOT | P99 TPOT | 吞吐 tok/s | Accept | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R2 基线 | main | allgather | 48 | 4/5 | 64 | 51 | **14.3** | 30.4 | 2,095 | 3.53 | |
| R3 | pr2 | fused_op cap5120 | 128 | 4/5 | 128 | **106** | **20.2** | 49.7 | **4,067** | 3.52 | 吞吐×1.94；TPOT 超线 |
| R4 | pr2 | fused_op cap5120 | 128 | **5/6** | 128 | ~106 | **更差** | — | — | — | 降了，路线C-1否决 |
| R5 | pr2 | fused_op cap5120 | **96 + D fused_op** | 4/5 | 96 | 81 | **14.4** | 39.5 | **3,983** | 3.52 | 见拆解 |
| **R6 最优** | pr2 | fused_op cap5120 | **128 + D fused_op** | 4/5 | 128 | **111** | **17.2** | 48.5 | **4,634** | 3.45 | 单卡 579 tok/s |

单卡输出吞吐 R3 = 508 tok/s（目标 1241，差 ×2.4）。

## 已否决

- **steps 4→5 / draft 5→6**：TPOT 反而降级。第 5 步接受率不足以抵消 verify batch 变宽的成本。
- **教训：speculative 参数 P/D 必须同步改**，否则 mamba slot 尺寸不匹配（src=43008 vs dst=49152），KV transfer 直接报错。

## R5 拆解：表面"没收益"，实际有

| | R3 (c=128, D=low_latency) | R5 (c=96, D=fused_op) |
|---|---|---|
| 实际并发 | 106 | 81 |
| Median TPOT | 20.2 | **14.4** |
| 吞吐 | 4067 | 3983 |
| 单 token 处理时间 | 191 µs | **178 µs** |

- **吞吐**：并发等比缩放的理论值是 3110（= 4067×81/106），实际 3983 → **fused_op 净提升 +28%**
- **单 token 效率**：191µs → 178µs，**+6.8%**
- **Median TPOT 14.4 < 20 达标**，P99 39.5 仍超
- 结论：**D 侧 fused_op 有真实收益，但被"并发 96 vs 128"的减负效应遮住了**。正确比较是同并发下比：R5 配置若跑 c=128，吞吐应显著超 R3

## 当前最优配置（R5 栈）

- 代码 pr2（55315+56494）
- P: fused_op cap=5120；D: fused_op（cap 自动=96×5=480）
- D max_run=96, mamba=96, mem-frac 0.82, graph bs ≤96
- spec 4/5

## 关键事实（已验证）

- D `server_info`：attn_dp=1，effective_max_running_per_dp=48（无 A3 的除法病）；token_capacity=4.4M
- mamba cache 默认 1:1 跟 max_running
- P fused_op **不填 P_CAP 会申请 35.66GiB 对称缓冲**（=max_prefill_tokens 40960 直接当容量）→ 必填 P_CAP
- P_CAP=5120 = chunk40960/CP8 理论值；4096 会把 chunk 切成两段
- router 用 `--worker-urls P D --policy round_robin` 是官方 PD 形态（PD 感知，无需分流参数）
- R1 的 98.6% 命中率疑云：未解，挂起（R2/R3 的 98.8% 是 gsp 真命中）

## 计划队列

1. [ ] 对照 A3 脚本找 A3/A5 部署策略差异
2. [ ] D 侧开 fused_op（A3 同款打法，cap 自动 = max_run×draft = 640）
3. [ ] aisbench 对齐团队口径（未装，pip 卡外网，待 wheel/同事拷贝）
4. [ ] profiling 深挖 decode 步时间构成

## 下一轮目标线

- 总吞吐 ≥ 9,928 tok/s（=1241×8）
- TPOT ≤ 20ms
- 数学约束：吞吐 ≈ 并发/TPOT ⇒ TPOT=20 时需 ~200 并发，或先压 TPOT

## R6 判定（2026-12-09 22:4x）

| | R3 (c128, low_latency) | **R6 (c128, D fused_op)** | 净变化 |
|---|---|---|---|
| 实际并发 | 106 | 111 | +5% |
| **吞吐** | 4067 | **4634** | **+14%** |
| **Median TPOT** | 20.2 | **17.2** | **-15%，达标** |
| P99 TPOT | 30.4→49.7(R3实际) | 48.5 | 持平（tail 是排队贡献） |
| Accept | 3.52 | 3.45 | -2%（噪声内） |

**同并发同 seed 正面 PK：fused_op 在 D 侧完胜（吞吐+14%、TPOT-15%）。**
当前栈 = R6 配置。单卡 579 tok/s，目标 1241 还差 ×2.14。

## 距离目标的分析

吞吐 4634 → 9928 需要 ×2.14。已知杠杆：
1. 并发还有余量（111 实际 vs 128 上限没打满；KV 池 4.4M 支撑 128×17k=220万 OK）
2. 并发加到 160-192 时 TPOT 会超 20（R3→R6 曲线外推：并发×1.5 ⇒ TPOT ≈ 22-25）→ **纯加并发到不了，必须压 TPOT**
3. TPOT 构成未拆 → **profiling 是下一步**（decode 步内 attention / MoE dispatch / GEMM / 通信占比）
4. page 128、hicache、D graph 优化是候选变量，等 profiling 指路

## 决定：先 profiling 再调参

---

## Profiling 解剖（2026-12-10 凌晨，详见 PROFILING_ANALYSIS.md）

**decode 一步 100ms：NPU 真算 20ms，68ms 在等 host 和等慢卡。**

| 阶段 | host | NPU busy | 症结 |
|---|---|---|---|
| draft | 38.5 | 2.8 | `init_forward_metadata_out_graph` ×3 = 30.7ms，全是 D2H 同步 |
| verify | 28.0 | 6.4 | `eagle_prepare_for_verify` 21.6ms，同一个函数 |
| draft_extend | 20.5 | 19.3 | 唯一健康的阶段 |
| 调度 | 13.3 | 3.6 | |

- 每步 **73 次 device→host 隐式同步**（floor_divide ×20、tensor.to ×37…），单次 200~800µs，合计 ~18ms
- **host 快慢卡实锤**：EP2/EP6 draft 28ms vs EP5/EP7 39ms，同一段 Python；42 层 forward 起点 8 rank 偏差 21~26ms
- kernel 层无快慢卡（MegaMoE 跨 rank spread 0.00ms）—— 慢的全是 host
- `SGLANG_SET_CPU_AFFINITY` 我们没开（默认 False），A3 和官方文档都开了

**prefill 16k 4.7s：MegaMoE 1.62s 实际是在等 EP4；CP8 reduceScatter 中位 33ms（有效带宽 ~0.5GB/s，异常低）；真实计算 <1%。EP4 每层晚 20~85ms 开始，它前面 NPU 是空的（host 慢）。**

同事的三个判断（MTP1↔2 空泡 / MTP2 快慢卡 / MTP3-5 快慢卡+空泡）**全部成立**，且是同一根因。

### 优化优先级
P0 消灭 decode 路径 D2H 同步（−10~20ms）→ P1 draft 三次元数据合一（−5~10ms）→ P2 CPU 亲和 + host 对齐（−5~10ms）→ P3 prefill EP4 + CP 通信 → P4 小算子融合
