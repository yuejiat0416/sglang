# GLM-5.3-Flash @ 950DT — Profiling 解剖报告（R6 栈，单请求 16k→64）

> 数据来源：`bench/traces/{decode,prefill}/R6_*/*/ASCEND_PROFILER_OUTPUT/{trace_view.json, kernel_details.csv}`，8 rank 全量。
> 采集方式：`bench_serving --profile`，1 条请求 16372 输入 / 64 输出，走 router。
> **口径提醒**：单请求 trace。绝对值 ≠ 128 并发下的 R6 数字（TPOT 17.2ms），但**结构性问题**（空泡、快慢卡、同步）在并发下只会更严重，不会消失。
> 复现脚本：`python3 bench/traces/decode_step_anatomy.py <trace_view.json> [step]`

---

## 0. 一句话结论

**decode 一步 100ms 里，NPU 真正在算的只有 20ms，其余 80ms 是 host 侧在准备元数据（含大量 device→host 同步）和等最慢的卡。** 优化 TPOT 的主战场不在 kernel，在 host。

---

## 1. 先教你看 trace：三个概念

### 1.1 trace_view.json 是什么
Chrome Trace 格式（Perfetto / chrome://tracing 直接打开）。每行事件 = `(pid, tid, name, ts, dur)`。msprof 把它分成了几层：

| pid | 含义 | 你要看什么 |
|---|---|---|
| `Python`（pid=进程号） | host 侧 Python 调用栈 | `eagle_worker_v2.py: draft/verify`、`init_forward_metadata` |
| `CANN` | aclXX 算子下发 | `aclrtLaunchKernel` 次数 |
| `Ascend Hardware` → `Stream N` | **NPU 上的硬件流**，每条是一个 task queue | `MegaMoe`、`MatMulV3`、`SparseFlashAttention`（真计算）；`NOTIFY_WAIT`/`EVENT WAIT`（**在等**） |
| `Computing / Communication / Free` | msprof 的汇总轨 | 一眼 Busy vs Free |

**看图口诀**：先看 `Computing` 轨哪里是空的 → 空的地方上去找对应时刻 Python 侧在干什么 → 那就是空泡的成因。

### 1.2 空泡（bubble）
NPU 计算流上两个 kernel 之间的空闲。分三类：
- **host 空泡**：host 还没把下一个 kernel 下发下来（CPU 忙于 Python / 同步）→ 看计算流 `dur` 很长的 `EVENT WAIT` + Python 侧同时在跑长函数
- **通信空泡**：在等别的 rank → 通信流 `NOTIFY_WAIT` 很长
- **调度空泡**：两步之间调度器在处理 → 看前后两个 `forward` 的间隔

### 1.3 快慢卡（rank skew）
EP8 下 8 张卡同步执行，**每一步都要等最慢的那张**。成因两种：
- **host 快慢**：各 rank 的 Python 进程跑元数据准备耗时不同（CPU 调度/内存/NUMA），快的 rank 算完在通信里等慢的
- **kernel 快慢**：同一 kernel 在不同卡上耗时不同（温度/频率/数据分布）

**怎么量**：把 8 个 rank 的 `kernel_details.csv` 按 kernel 序号对齐，比 `Start Time` 和 `Duration`。

---

## 2. Decode 一步（100ms）的解剖

### 2.1 四个阶段

| 阶段 | host 耗时 | NPU 真实 busy | NPU 空闲 | 在干什么 |
|---|---|---|---|---|
| **draft** | 38.5 ms | **2.8 ms** | 35.7 ms | 4 步 MTP draft，但 **30.7ms 花在 `init_forward_metadata_out_graph`** |
| **verify** | 28.0 ms | 6.4 ms | 21.6 ms | target 验证 5 个 draft token；21.6ms 在 `eagle_prepare_for_verify` |
| **draft_extend** | 20.5 ms | **19.3 ms** | 1.2 ms | 42 层完整 forward（这里 NPU 是满的） |
| **调度间隙** | 13.3 ms | 3.6 ms | 9.7 ms | `get_next_batch_to_run`、`run_batch` 准备 |
| **合计** | **100.3 ms** | **32.1 ms** | **68.2 ms** | |

> `draft`/`verify` 的 NPU busy 之所以低，是因为它们的计算跑在 **stream 147**（draft graph）上，本体只需 2~6ms；其余时间 NPU 在等 host。

### 2.2 draft 阶段的 30.7ms 去哪了

```
draft() 40.2ms
└─ eagle_draft_cuda_graph_runner.execute  36.3ms
   └─ init_forward_metadata_out_graph      30.7ms   ← 3 个 backend 各调一次 (9.9 + 7.0 + 13.8)
      ├─ ascend_backend._apply_cuda_graph_metadata    12.5ms
      │    └─ max_len = attention_kv_lens_cpu.max().item()   ← CPU 侧，不该慢
      │    └─ metadata.block_tables[:bs,:n].copy_(req_to_token[...])  ← device 切片+拷贝
      └─ ascend_dsa_backend._replay_dsa_metadata        18.1ms
           ├─ _cache_lens_device     3.7ms   (seq_lens.to(int32) on device)
           ├─ _query_lens_device     3.1ms
           └─ torch.floor_divide    ×12     4.5ms   (每次 266us~771us!)
```

**本步 device→host 同步统计**（Python 侧 `<built-in>`）：

| 操作 | 次数/步 | 总耗时 | 单次中位/最大 |
|---|---|---|---|
| `tensor.floor_divide` (page_size 除法) | 20 | 8.1 ms | 266 / 771 µs |
| `tensor.to()` (dtype/device 转换) | 37 | 7.9 ms | 230 / 1000 µs |
| `tensor.int()` | 5 | 1.1 ms | 170 µs |
| `tensor.item()` | 11 | 1.1 ms | — |
| **合计** | 73 | **~18 ms/步** | |

这些操作每次 200~800µs，是**正常 CPU 运算的 50~100 倍**——它们不是在算，是在等 NPU 把上一个异步 kernel 跑完（隐式同步点）。**这正是 PR 56494 想消灭的东西，但它只改了 EXTEND 路径，decode/draft 路径（`_apply_cuda_graph_metadata` / `_replay_dsa_metadata`）一处没动。**

### 2.3 verify 阶段的 28ms

```
verify() 28.0ms
├─ eagle_prepare_for_verify          21.6ms
│  └─ decode_cuda_graph_runner.load_batch  19.5ms
│     └─ _init_replay_attn_metadata      16.7ms
│        ├─ hybrid_linear_attn_backend.init_forward_metadata_out_graph  16.3ms
│        │  └─ ascend_dsa_backend._replay_dsa_metadata   11.1ms  ← 和 draft 阶段同样的函数
│        └─ hybrid._replay_metadata (mamba)               5.2ms
├─ forward_batch_generation (真 forward)  1.2ms   ← NPU 实际只需这么点
├─ accept_draft_tree                  1.5ms
└─ commit_mamba_states_after_verify   1.9ms
```

同样：**27.9ms 里 host 准备占 26ms，NPU 真算 1.2ms。**

### 2.4 快慢卡证据

| rank | draft 阶段 host 耗时 | init_meta | 同步总耗时/步 |
|---|---|---|---|
| **EP6** | **27.5 ms** | 20.2 | 12.1 ms |
| **EP2** | **28.0 ms** | 20.5 | 12.3 ms |
| EP3 | 34.4 | 25.0 | 15.4 |
| EP1 | 36.6 | 26.6 | 16.1 |
| EP0 | 38.5 | 28.6 | 17.1 |
| EP4 | 38.7 | 27.3 | 16.5 |
| EP5 | 38.7 | 27.4 | 17.1 |
| EP7 | 38.9 | 27.8 | 16.7 |

- **同样的 Python 代码，EP2/EP6 比 EP5/EP7 快 11ms**——纯 host 快慢卡。差异全在 `floor_divide` / `.to()` 的单次延迟（222us vs 247us × 70 次）。
- 后果：每步 42 层 target forward 的**起点跨 rank 偏差 21~26ms**。快的卡在 `MegaMoe` 的 all-to-all 里等慢的卡。
- 这解释了"**MTP2 快慢卡**"：verify 的 forward 是 42 层完整前向，起点偏差最大。
- **kernel 层面没有快慢卡**：42 层 MegaMoE 跨 rank 时长 spread 中位 0.00ms，max 0.01ms——NPU 本身很一致，慢的全是 host。

### 2.5 NPU 真实计算构成（Stream 183，整段 674ms busy）

| 类别 | 占比 | 说明 |
|---|---|---|
| MegaMoE | 34.4% | fused dispatch+GEMM+combine |
| GEMM (MatMulV3 / QuantBatchMatmul) | 19.2% | attention 投影、lm_head |
| DSA attention (SglSparseFlashAttention 等) | 12.8% | 16k 上下文的稀疏 attention |
| MHC (MhcPreSinkhorn/MhcPost) | 6.7% | GLM 的 hyper-connection |
| KDA (线性注意力) | 6.1% | |
| 小算子 (Cast/Add/Fill/Range/Select…) | 15.5% | **每个 1~5us，一万个**——典型 launch-bound |
| Quant / Norm | 5.4% | |

**注意**：这是占 NPU busy 的比例，而 busy 只占步长的 32%。换算到 100ms 一步：MegaMoE 真实占 7ms，GEMM 4ms，所有计算加起来 20ms。

---

## 3. Prefill 16k 一次 forward（4.7s，TTFT 1.49s@128并发 的单请求版）

### 3.1 时间去哪了

| 项 | 时长 | 占比 | 说明 |
|---|---|---|---|
| **MegaMoe**（fused，含 all-to-all 等待） | 1.62 s | 35% | **实际计算 <1ms/层**（aic_mac 88µs, aic_mte2 254µs）；其余是在 all-to-all 里**等其它 rank** |
| **hcom reduceScatter** (CP8) | 1.02 s | 22% | 中位 33ms/次，×37 |
| **hcom allGather / allReduce** (CP8) | 0.91 s | 19% | 中位 13ms/次，×66 |
| 真实其它计算（KDA/attention/GEMM…） | **0.03 s** | **0.6%** | |
| 完全空闲 | 0.66 s | 14% | |
| **span** | **4.70 s** | | |

**每层 ~100ms 的构成：MegaMoe 等待 39 + reduceScatter 24 + allGather 22 + 空闲 16 + 真实计算 <1。**

### 3.2 慢卡是 EP4

8 rank 对齐每层 MegaMoe 的 `Start Time`：

```
layer  EP0   EP1   EP2   EP3   EP4    EP5   EP6   EP7
  1    +0.0  +0.0  +0.0  +0.0  +47.5  +0.0  +0.0  +0.0   ← 其它 7 卡同时开始，等 EP4 47ms
  2    +0.0  +0.0  +0.0  +0.0  +19.7  +0.0  +0.0  +0.0
  3    +0.0  +0.0  +0.0  +0.0  +45.1  +0.0  +0.0  +0.0
  4    +0.3  +0.0  +2.0  +4.8  +85.2  +0.0  +0.0  +5.2
```

- **EP4 的 MegaMoe 永远最后开始（晚 20~85ms），且只跑 0.3ms**——它一到，别人立即结束。
- **其它 7 个 rank 的 MegaMoe "耗时" 20~85ms 全是在等 EP4**。
- EP4 的 kernel 时间线上，MegaMoe 之前只有 `SglChunkKdaFwd 290µs`——**它的 NPU 不是在算，是在等 host 下发**。和 decode 侧同一个病：**host 慢**。
- EP4 和别人的通信模式也不同：它走 `allGather`，别人走 `reduceScatter`——`--cp-strategy interleave` 下 rank 角色不对称，**EP4 可能承担了更重的 host 侧工作**（待查 `prefill_route.py`）。

### 3.3 CP8 集合通信的带宽离谱地低

reduceScatter 中位 33ms。CP8 下每 rank 的 attention 输出 ≈ 2048 token × 4096 hidden × bf16 = 16MB → **有效带宽 ~0.5 GB/s**，而 950DT 的 HCCS 应在 100+ GB/s 量级。要么这个 33ms 大部分也是在等（等最慢 rank 到达集合点），要么 `reduce_scatter_along_dim` 走了非对称内存路径。**这个数字本身就是一个要追的线索**，和 EP4 慢卡很可能是同一件事的两面。

---

## 4. 对照你同事给的三个方向

| 同事的判断 | 数据验证 | 结论 |
|---|---|---|
| **MTP1↔MTP2 有空泡，~5ms（H20 200µs）** | draft 阶段 40ms 里 NPU 只忙 2.8ms；4 个 MTP 步之间的空泡 = `_replay_dsa_metadata` + `_apply_cuda_graph_metadata` 各 ~4.5ms + 2.5ms。单步 MTP 间空泡实测 **3~9ms** | **成立，且比 5ms 更严重**。根因是 host 元数据 + D2H 同步，不是 kernel |
| **MTP2 快慢卡 + 空泡（host 下发有快有慢）** | verify 阶段 42 层 forward 起点 8 rank 偏差 **21~26ms/步**；host draft 耗时 EP2/EP6 28ms vs EP5/EP7 39ms | **完全成立**。"host 下发有快有慢" = 各 rank Python 进程的同步延迟不同 |
| **MTP3/4/5 快慢卡与空泡** | draft 的 3 个 call_fn（对应 draft step）耗时 9.9/7.0/13.8ms 逐次变长；第 3 次 13.8ms 里 `_replay_dsa_metadata` 9.3ms | **成立**，越往后的 draft step 元数据越重 |

**三者是同一个根因的三个表现：host 侧每步做 70+ 次隐式 device→host 同步，每次 200~800µs，且各 rank 不同步。**

---

## 5. 优化方案（按 ROI 排序）

### P0 — 消灭 decode 路径的 D2H 同步（预期 TPOT −20~30ms/步，即 −20~30%）

PR 56494 只改了 EXTEND 路径。**同一手法的三个落点**（都在 `ascend_backend.py` / `ascend_dsa_backend.py`）：

| 落点 | 现状 | 改法 |
|---|---|---|
| `_apply_cuda_graph_metadata` L1350 | `max_len = attention_kv_lens_cpu.max().item()` ← 这个已是 CPU，OK；但 `metadata.block_tables[:bs,:n].copy_(req_to_token[...])` 的 `n` 依赖它，且 `fill_`/`copy_` 之间有隐式同步 | 把 `bs`、`max_seq_pages` 等标量**全部从 `seq_lens_cpu` 推导**，避免任何 device 标量做切片边界 |
| `_replay_dsa_metadata` L334-337 | `_batch_max_kv_len` 已用 `seq_lens_cpu` ✓；但 `_cache_lens_device` / `_query_lens_device` 返回 **device tensor**，后面 `metadata.pool_key_lens.copy_(cache_lens // ratio)` 的 `//` 和 `%` 在 device 上算完又被 `.copy_` 同步 | `cache_lens`/`query_lens` 的 host 版本同时维护一份（scheduler 已经有 `seq_lens_cpu`），pool 元数据直接用 host 版 copy_ 进去 |
| 全局 | `torch.floor_divide` ×12/步，每次 266~771µs | page_size 是常量，`token_table[:, ::page_size] // page_size` 应该在 **capture 时**固定到 graph 里，replay 只 copy_ 索引 |

**为什么这是 P0**：draft 40ms + verify 28ms = 68ms 里，有 **~50ms 是 host 在做可以离线/合并的元数据**。NPU 实际需要 <10ms。压掉一半就是 TPOT 从 17 → 10ms 以下。

### P1 — 把元数据准备从 3 次合并成 1 次（预期 −10ms/步）

`init_forward_metadata_out_graph` 在 draft 阶段被调 **3 次**（9.9 + 7.0 + 13.8ms），对应 3 个 draft step。但三者的 `seq_lens` 只差 `speculative_step_id`（+0/+1/+2）。**一次算好三份 page table，replay 三次**，省 2/3。

### P2 — 消除 host 快慢卡（预期 −10~15ms/步，8 rank 对齐后）

EP2/EP6 比 EP5/EP7 快 11ms。即便 P0/P1 做了，剩余的 host 工作仍会有 rank 间抖动。两个方向：
- **CPU 亲和——我们目前根本没开**。`SGLANG_SET_CPU_AFFINITY` 默认 `False`（`environ.py:2265`），我们的 `serve_950dt.sh` 没设。A3 脚本和官方文档都设了 `=1`。开了之后 `set_gpu_proc_affinity(gpu_id)` 会把每个 TP rank 的 scheduler 进程绑到 `总物理核/8` 个专属核（`utils/process.py:308`）。**8 个 scheduler 进程目前是自由竞争 CPU 的**，这正是"host 下发有快有慢"的温床。另外 `numa_bind_to_node` 会按 gpu_id 绑 NUMA——这个默认开（除非 `SGLANG_NUMA_BIND_V2`），但要确认 950DT 容器里 `get_numa_node_if_available` 能拿到正确节点。
- **把 host 元数据也变成 device 操作**：page table 更新本质是 gather，可以在 NPU 上做一个 kernel 完成，host 只下发一条

**这一项明天可以零代码验证**：`SGLANG_SET_CPU_AFFINITY=1` 加到启动环境变量重跑 R6，看 8 rank 的 draft 耗时是否收敛到同一水平。

### P3 — prefill 侧 EP4 慢卡 + CP 通信（预期 TTFT −30~50%）

- 查 `--cp-strategy interleave` 下 EP4 的角色（`layers/dcp/prefill_route.py`），为何它走 allGather 别人走 reduceScatter
- 实测 `hcom_reduceScatter` 33ms 的真实带宽，对比 `HCCL_BUFFSIZE`（我们设的 1024，A3 用 1200）、`HCCL_SOCKET_IFNAME`（我们没设）
- MegaMoe 的 "1.62s" 其实是等 EP4，修好 EP4 后 prefill 可能直接砍半

### P4 — 小算子融合（预期 NPU busy −20%，但只在 P0~P2 之后才有意义）

一万个 1~5µs 的 Cast/Add/Fill/Range，典型 launch-bound。torch_npu 的图模式（`--enable-torch-compile` 类）或 TBE 融合能减一半。**但现在 NPU 有 68% 时间在闲，这个不急。**

### 已验证无效 / 否决
- 投机步数 4→5（R4）：verify batch 变宽，TPOT 反升
- decode fused_op 单看报表"没收益"：拆解后 +28% 吞吐净贡献，已采纳

---

## 6. 建议的下一步（明天按序做，今晚不动机器）

| # | 动作 | 成本 | 预期 | 性质 |
|---|---|---|---|---|
| 1 | `SGLANG_SET_CPU_AFFINITY=1` 加环境变量，重跑 R6 | 零代码，重启 | 8 rank host 耗时收敛，TPOT −2~5ms | **先做这个** |
| 2 | 同一条 bench 跑 3 次，看 EP2/EP6 是否**总是**快 | 10 分钟 | 固定快慢=软件角色不对称；随机=OS 调度 | 诊断 |
| 3 | P0 patch：`_replay_dsa_metadata` / `_apply_cuda_graph_metadata` 用 host 版 seq_lens，消灭 floor_divide/to 同步 | ~50 行，和 PR 56494 同手法 | TPOT −10~20ms | 代码 |
| 4 | P1：draft 三次 init 合一 | ~30 行 | −5~10ms | 代码 |
| 5 | prefill EP4：读 `layers/dcp/prefill_route.py` + `cp_tp_group_sharing_hook.py`，查 interleave 下 rank 4 的角色；试 `HCCL_BUFFSIZE=1200`、设 `HCCL_SOCKET_IFNAME` | 读码 + 2 次重启 | TTFT −30% | 诊断 |
| 6 | `cat /proc/<scheduler_pid>/status \| grep Cpus_allowed_list` ×8 | 1 分钟 | 确认亲和是否生效、NUMA 分布 | 只读 |

**P0+P1+P2 叠加的保守估计**：一步 100ms → 65~70ms（host 元数据 50→15ms，快慢卡 11→3ms）。换算到 128 并发的 R6（TPOT 17.2）：**TPOT → 11~13ms**，同并发吞吐 ×1.3~1.5，单卡 579 → 750~870 tok/s。离 1241 还差一截，但那是下一步（小算子融合 / 投机参数重调 / P 侧）的事。

**我可以先出 P0 的 patch 给你 review，再上机。** 今晚没动机器上任何东西。
