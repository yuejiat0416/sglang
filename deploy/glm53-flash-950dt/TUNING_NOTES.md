# GLM-5.3-Flash @ Ascend 950DT SGLang 性能调优 — 现状总结

> 整理时间：2026-12-10。供外部协作者快速了解背景、数据与卡点。

---

## 1. 目标

| 指标 | 目标 | 现状（R6） | 差距 |
|---|---|---|---|
| 单卡 decode 输出吞吐 | **1241 tok/s** | 579 tok/s（8 卡合计 4634） | **×2.14** |
| TPOT | **≤ 20 ms** | 17.2 ms（median），P99 48.5 | median 达标，tail 超 |
| 场景 | 16k 输入 / 1k 输出，~99% 前缀命中，走 router PD 分离 | | |

吞吐 = 并发 × accept_len / TPOT。要 9928 tok/s 总吞吐，TPOT=20 时需 ~200 并发；当前 TPOT 17.2 下 111 并发只有 4634。**纯加并发到不了（TPOT 会随并发涨过 20），必须压 TPOT。**

---

## 2. 环境

| 项 | 值 |
|---|---|
| 硬件 | 2 × Ascend 950DT 8 卡（arch35，91.75 GB/卡） |
| 模型 | GLM-5.3-Flash W8A8 MXFP8（MoE + DSA 稀疏 attention + KDA 线性注意力 hybrid，42 层 MoE，MHC hyper-connection） |
| 代码 | sglang main @ 35aa932（12-09）+ PR 55315（MegaMoE per-rank 容量）+ PR 56494（消除 MTP prefill 两次 D2H） |
| P 节点 | TP8 EP8 **CP8**（interleave）chunk 40960 max_run 32，moe `prefill: fused_op, cap=5120` |
| D 节点 | TP8 EP8 page 64 kv fp8_e4m3 max_run 128，moe `decode: fused_op`（cap 自动 = 128×5） |
| 投机 | NEXTN 4 步 / 5 draft token，accept_len 3.52 |
| KV 传输 | mooncake + memfabric (device_urma) |
| CANN | 9.2.0，镜像自带（没用同事的 kernel-post17 / cann-memfabric） |

---

## 3. 实验进展（全部走 router，`bench_serving --pd-separated`，gsp 数据集）

| # | 变量 | 并发 | 实际并发 | Median TPOT | 吞吐 tok/s | 结论 |
|---|---|---|---|---|---|---|
| R2 基线 | main, allgather/low_latency | 64 | 51 | 14.3 | 2,095 | |
| R3 | pr2, P fused_op cap5120, D max_run 128 | 128 | 106 | 20.2 | 4,067 | 吞吐 ×1.94 |
| R4 | + spec 5/6 | 128 | — | 更差 | — | **否决**，verify batch 变宽 |
| R5 | + D fused_op, max_run 96 | 96 | 81 | 14.4 | 3,983 | 拆解后 fused_op 净贡献 **+28%** |
| **R6 最优** | R5 配置 + max_run 128 | 128 | 111 | **17.2** | **4,634** | 同并发 vs R3：吞吐 +14%，TPOT −15% |

**关键事实**
- P 侧 fused_op 不填 `fused_op_max_tokens_per_rank` 会申请 **35.66 GiB** 对称缓冲（默认取 max_prefill_tokens 40960）→ OOM。cap=5120 = chunk/CP8 是必填项。
- speculative 参数 P/D 必须同步改，否则 mamba slot 尺寸不匹配（43008 vs 49152），KV transfer 报错。
- decode fused_op 单看报表"没收益"是错觉：并发 128→96 的减负效应掩盖了它，等比折算后 +28%。

---

## 4. Profiling 解剖（单请求 16k→64 trace，8 rank 全采）

### decode 一步 100ms：NPU 真算 20ms，68ms 在等

| 阶段 | host 耗时 | NPU busy | 问题 |
|---|---|---|---|
| draft（4 步 MTP） | 38.5 ms | **2.8 ms** | `init_forward_metadata_out_graph` 调 3 次 = 30.7ms |
| verify | 28.0 ms | 6.4 ms | `eagle_prepare_for_verify` 21.6ms，同一个函数 |
| draft_extend（42 层真前向） | 20.5 ms | 19.3 ms | 唯一健康 |
| 调度间隙 | 13.3 ms | 3.6 ms | |

**每步 73 次隐式 device→host 同步**：`floor_divide` ×20（单次 266~771µs）、`tensor.to()` ×37、`.int()` ×5、`.item()` ×11，合计 ~18ms/步。这些是等 NPU 完成上一个异步 kernel 的同步点。

**host 快慢卡实锤**：同一段 Python，EP2/EP6 的 draft 28ms，EP5/EP7 39ms。42 层 forward 起点 8 rank 偏差 21~26ms/步。kernel 层无快慢卡（MegaMoE 跨 rank spread 0.00ms）。

**PR 56494 只改了 EXTEND 路径，decode/draft 路径的 `_replay_dsa_metadata` / `_apply_cuda_graph_metadata` 没动**——这是 P0。

### prefill 16k 单次 4.7s（TTFT 1.49s@128 并发）

| 项 | 时长 | 说明 |
|---|---|---|
| MegaMoe | 1.62 s | **实际计算 <1ms/层**，其余在 all-to-all 等 EP4 |
| hcom reduceScatter (CP8) | 1.02 s | 中位 33ms/次，有效带宽 ~0.5 GB/s，异常低 |
| hcom allGather/allReduce | 0.91 s | 中位 13ms |
| 真实其它计算 | 0.03 s | |
| 空闲 | 0.66 s | |

**EP4 是慢卡**：每层比其它 7 卡晚 20~85ms 开始 MegaMoe，只跑 0.3ms；其它卡 20~85ms 的"MegaMoE 耗时"全是在等它。EP4 走 allGather，别人走 reduceScatter（interleave 下角色不对称）。EP4 的 NPU 在 MegaMoe 前是空的——同样是 host 慢。

---

## 5. 优化方案（按 ROI）

| 优先级 | 动作 | 预期 | 状态 |
|---|---|---|---|
| **P0** | decode 路径消灭 D2H 同步：`_replay_dsa_metadata` / `_apply_cuda_graph_metadata` 全部用 host 版 `seq_lens_cpu`，page table 索引在 capture 时固定 | TPOT −10~20ms | 待写 patch（~50 行，56494 同手法） |
| **P1** | draft 三次 `init_forward_metadata` 合一（三份只差 speculative_step_id） | −5~10ms | 待做 |
| **P2** | `SGLANG_SET_CPU_AFFINITY=1`（我们没开，A3 和官方文档都开了） | 快慢卡收敛，−5~10ms | **零代码，明天先验证** |
| P3 | prefill EP4 慢卡 + CP 通信带宽（`HCCL_BUFFSIZE`、`HCCL_SOCKET_IFNAME`、interleave 角色） | TTFT −30% | 待诊断 |
| P4 | 一万个 1~5µs 小算子融合 | NPU busy −20%，但 NPU 68% 在闲，不急 | 后置 |

P0+P1+P2 叠加保守估计：100ms → 65ms，R6 TPOT 17.2 → 11~13ms，同并发吞吐 ×1.3~1.5（单卡 750~870）。

---

## 6. 已否决 / 踩过的坑

- 投机步数 4→5 / draft 5→6：verify batch 变宽，TPOT 反升
- 同事说"decode 开 MegaMoE 没收益"：实测 +28%，已采纳
- bench 直连 P/D 节点：团队口径必须走 router
- `--dataset-name random` 会下载 ShareGPT，无外网环境用 `random-ids`
- MegaMoE 默认容量 35GB OOM；spec 参数 P/D 不同步会炸 KV transfer

---

## 7. 希望一起分析的问题

1. **P0 的具体改法**：`_replay_dsa_metadata` 里 `cache_lens // ratio`、`% ratio`、`token_table[:, ::page_size] // page_size` 这些 device 运算，哪些可以在 graph capture 时固化、哪些必须每步算？`seq_lens_cpu` 能否完全替代 device 版？
2. **prefill EP4 为什么慢**：`--cp-strategy interleave` 下 rank 角色如何分配？EP4 走 allGather 而非 reduceScatter 是否意味着它承担了额外的 host 侧 gather 工作？相关代码在 `layers/dcp/prefill_route.py`、`arg_groups/cp_tp_group_sharing_hook.py`。
3. **CP8 reduceScatter 33ms 是否正常**：16MB / 33ms ≈ 0.5 GB/s，HCCS 应该 100+ GB/s。是等慢 rank 还是 `reduce_scatter_along_dim` 走了慢路径？
4. **TPOT 到 1241 的剩余路径**：P0~P2 之后单卡 750~870，到 1241 还差 ×1.5。候选：小算子融合、accept_len 提升（3.52 → ?）、P 侧 TTFT 对 decode 的干扰。哪个性价比最高？

---

## 附：文件索引

- 完整 profiling 报告：`bench/PROFILING_ANALYSIS.md`
- 实验记录：`bench/RESULTS.md`
- A3 vs 950DT 部署差异：`bench/A3_vs_950DT_差异对照.md`
- 启动脚本：`bench/serve_950dt.sh`
- trace 解析脚本：`bench/traces/decode_step_anatomy.py`
- 原始 trace：`bench/traces/{decode,prefill}/`（8 rank × trace_view.json + csv）
