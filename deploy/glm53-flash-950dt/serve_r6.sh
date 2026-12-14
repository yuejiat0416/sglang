#!/usr/bin/env bash
# ============================================================================
# GLM-5.3-Flash @ Ascend 950DT — R43 完整 PD 最优部署脚本
#
#   P (.96): TP8 / EP8 / CP8，FlashKDA，prefill=fused_op，cap=5120
#   D (.97): TP8 / EP8 / attention DP4，decode=fused_op，cap=1120
#   D: max-running/Mamba=128，显式图档 1～128
#   NEXTN: 4 steps / topk 1 / 5 draft tokens
#   R43 最佳：128k/1k、90% cache、c32/128，1727.87 tok/s，
#             mean TTFT 6.231s，mean TPOT 10.81ms，128/128成功。
#
# 代码：本分支包含 DSA replay、PR #55315、#56494、#56496。
# P/D 使用同一份代码；P 设置 SGLANG_ASCEND_FLASH_KDA=1，D 不设置。
# 外部算子包安装到 $RUN/flashkda-python；导入 adapter 随本目录提供。
#
# 用法（在各自节点的容器内执行）：
#   bash deploy/glm53-flash-950dt/serve_r6.sh prefill  # 96
#   bash deploy/glm53-flash-950dt/serve_r6.sh decode   # 97
#   bash deploy/glm53-flash-950dt/serve_r6.sh router   # 96，P/D 就绪后
# ============================================================================
set -eo pipefail

RUN=${RUN:-/home/t00906307}
MODEL=${MODEL:-/home/weight/GLM-5.3-Flash-w8a8-mxfp8}
P_HOST=${P_HOST:-192.168.45.96}; P_PORT=${P_PORT:-18824}
D_HOST=${D_HOST:-192.168.45.97}; D_PORT=${D_PORT:-18825}
R_PORT=${R_PORT:-8001}
SGLANG_REPO=${SGLANG_REPO:-$RUN/sglang}
FLASHKDA_PYTHON=${FLASHKDA_PYTHON:-$RUN/flashkda-python}
DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

role=${1:-}
shift || true
attn_dp=1

case "$role" in
    prefill)
        host=$P_HOST; port=$P_PORT
        chunk=40960; max_running=32; mem_frac=${MEM_FRAC:-0.86}
        export PYTHONPATH="$FLASHKDA_PYTHON:$DEPLOY_DIR/flashkda-python${PYTHONPATH:+:$PYTHONPATH}"
        export SGLANG_ASCEND_FLASH_KDA=1
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32)
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512)
        moe_cfg='{"prefill":"fused_op","decode":"low_latency","fused_op_max_tokens_per_rank":5120}'
        ;;
    decode)
        host=$D_HOST; port=$D_PORT
        chunk=16384; max_running=128; mem_frac=${MEM_FRAC:-0.82}
        attn_dp=4
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 56 64 80 96 112 128)
        D_MOE_CAP=${D_MOE_CAP:-1120}
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=${SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS:-0}
        export SGLANG_ENABLE_SPEC_V2=1 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1 SGLANG_NPU_USE_MULTI_STREAM=1
        role_args=(--disaggregation-decode-enable-radix-cache --max-mamba-cache-size 128)
        moe_cfg="{\"prefill\":\"allgather\",\"decode\":\"fused_op\"${D_MOE_CAP:+,\"fused_op_max_tokens_per_rank\":${D_MOE_CAP}}}"
        ;;
    router)
        [[ -x /usr/local/bin/sgl-router ]] || { printf '缺少 /usr/local/bin/sgl-router\n' >&2; exit 1; }
        exec /usr/local/bin/sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
            --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
            --host "$P_HOST" --port "$R_PORT" --policy round_robin \
            --request-timeout-secs 600 "$@"
        ;;
    *) printf '用法：bash %s {prefill|decode|router}\n' "$0" >&2; exit 2 ;;
esac

if [[ " $(hostname -I) " != *" $host "* ]]; then
    printf '%s 应在 %s 的容器内启动（当前 hostname -I: %s）\n' "$role" "$host" "$(hostname -I)" >&2
    exit 2
fi
cd "$RUN"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$P_HOST,$D_HOST" NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"

[[ -d "$SGLANG_REPO" ]] || { printf '缺少代码目录 %s\n' "$SGLANG_REPO" >&2; exit 1; }
if [[ $role == prefill ]]; then
    [[ -d "$FLASHKDA_PYTHON" ]] || { printf '缺少 FlashKDA 算子目录 %s\n' "$FLASHKDA_PYTHON" >&2; exit 1; }
    [[ -f "$DEPLOY_DIR/flashkda-python/attention/flash_kda/torch_extension/__init__.py" ]] || {
        printf '缺少 FlashKDA 导入 adapter\n' >&2
        exit 1
    }
fi
[[ -r "$RUN/.admin-key" ]] || { printf '缺少 %s/.admin-key（管理接口鉴权用）\n' "$RUN" >&2; exit 1; }

# ---- CANN / kernel：使用镜像自带；个人覆盖目录存在时优先 ----
source /usr/local/Ascend/ascend-toolkit/set_env.sh
for vendor in customize custom_transformer; do
    v="$ASCEND_OPP_PATH/vendors/$vendor/bin/set_env.bash"
    [[ -r "$v" ]] && source "$v"
done
export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
[[ -d "$RUN/kernel-post17" ]] && export PYTHONPATH="$RUN/kernel-post17:$PYTHONPATH"
[[ -d "$RUN/cann-memfabric" ]] && export ASCEND_HOME_PATH="$RUN/cann-memfabric"
export SGLANG_HOST_IP="$host"

# ---- KV 传输：mooncake + memfabric ----
export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))' 2>/dev/null || true)
[[ -n ${mf_dir} && -r "$mf_dir/libmf_smem.so" ]] && export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---- 运行时开关 ----
unset ASCEND_LAUNCH_BLOCKING
export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
if [[ ${ENABLE_PROFILING:-0} == 1 ]]; then
    export ENABLE_PROFILING=1 SGLANG_PROFILE_WITH_STACK=False
fi
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024
export TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1

args=(
    --model-path "$MODEL" --served-model-name GLM-5.3-Flash
    --quantization modelslim --load-format auto --trust-remote-code
    --device npu --attention-backend ascend
    --tp-size 8 --pp-size 1 --attn-dp-size "$attn_dp" --ep-size 8 --nnodes 1
    --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
    --moe-ascend-ops-config "$moe_cfg"
    --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003
    --disaggregation-transfer-backend mooncake
    --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
    --mem-fraction-static "$mem_frac" --page-size 64 --max-running-requests "$max_running"
    --kv-cache-dtype fp8_e4m3
    --speculative-draft-model-path "$MODEL" --speculative-draft-kv-cache-dtype bf16
    --speculative-algorithm NEXTN --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5
    --pre-warm-nccl --watchdog-timeout 1200 "${graph_args[@]}"
    --enable-metrics --enable-cache-report
    --host "$host" --port "$port"
    "${role_args[@]}"
    --admin-api-key "$(cat "$RUN/.admin-key")"
)

echo "[serve_r43] role=$role host=$host port=$port repo=$SGLANG_REPO"
echo "[serve_r43] moe_cfg=$moe_cfg max_run=$max_running mem_frac=$mem_frac"
exec python3 -m sglang.launch_server "${args[@]}" "$@"
