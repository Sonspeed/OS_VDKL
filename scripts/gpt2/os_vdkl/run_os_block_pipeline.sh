#!/bin/bash
# One command, end to end: download -> phase 1 -> TIES merge + cache -> pick the RKL
# expert on validation -> phase 2 -> 5-benchmark x 5-seed eval -> table vs WASD.
#
#   bash scripts/gpt2/os_vdkl/run_os_block_pipeline.sh
#
# Re-running the same command after a crash continues where it stopped: finished
# stages are skipped (marker files) and the two training stages resume from the
# last finished epoch (model + optimizer + LR schedule + RNG + SGO replay buffer).
#
# Nothing is uploaded: OS_VDKL_NO_PUSH=1 blocks the Hub upload path, W&B is off,
# and every stage after the download runs with HF_HUB_OFFLINE=1.
#
# Settings (environment variables, defaults in brackets):
#   PROTOCOL [B]        B = WASD main setting (SFT init, OpenWebText LM loss, adaptive SGO), compare with WASD Table 3
#                       A = divergence setting (raw gpt2, no LM loss, no SGO), compare with WASD Table 2
#   RUN_NAME [k3_r16_last4]   GPUS [1]   PORT [2040]
#   BATCH [32] global batch per optimizer step   GRAD_ACC [1]   LR [1e-4]   SEED [10]
#   P1_EPOCHS [5]  P2_EPOCHS [20]   EVAL_BS [64]   P1_EVAL_BS [32]
#   K [3]  RANK [16]  ALPHA [16]  LORA_DROPOUT [0.05]  LAYERS [last4]  TARGETS [mlp.c_fc,mlp.c_proj]
#   LAMBDA_LOCAL [0.5]  MU_ORTHO [0.1]  TOP_M [64]  SINK_EPS [0.05]  SINK_ITERS [5]  ETA_SEM [0.05]
#   TIES_DENSITY [0.2]  TIES_LAMBDA [1.0]
#   RKL_POOL [experts]  experts = best of expert0..K-1 on validation; all = also merged_ties
#   P2_INIT [merged]    merged = TIES-merged student; sft = the protocol's usual init (as WASD)
#   RKL_BETA [0.5]  RKL_SCHEDULE [linear]  EXPERT_TEMP [1.0]  STUDENT_TEMP [2]
#   SKIP_PREPARE [0]  set 1 when the data and checkpoints are already in place
#
# Smoke-test knobs (defaults = the full run above):
#   TRAIN_NUM [-1] Dolly train examples (-1 = all)   DEV_NUM [1000] Dolly valid examples
#   TOTAL_ITERS [] cap optimizer steps per training phase (empty = epochs x steps/epoch)
#   LM_DATA_DIR [processed_data/openwebtext/gpt2/512/10M/]
#   EVAL_EXTRA_ARGS [] extra evaluate.py options for stage 5, e.g. "--dev-num 8"

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${ROOT}"

PROTOCOL=${PROTOCOL:-B}
RUN_NAME=${RUN_NAME:-k3_r16_last4}
GPUS=${GPUS:-1}
PORT=${PORT:-2040}
BATCH=${BATCH:-32}
GRAD_ACC=${GRAD_ACC:-1}
LR=${LR:-0.0001}
SEED=${SEED:-10}
P1_EPOCHS=${P1_EPOCHS:-5}
P2_EPOCHS=${P2_EPOCHS:-20}
EVAL_BS=${EVAL_BS:-64}
P1_EVAL_BS=${P1_EVAL_BS:-32}
K=${K:-3}
RANK=${RANK:-16}
ALPHA=${ALPHA:-16}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LAYERS=${LAYERS:-last4}
TARGETS=${TARGETS:-mlp.c_fc,mlp.c_proj}
LAMBDA_LOCAL=${LAMBDA_LOCAL:-0.5}
MU_ORTHO=${MU_ORTHO:-0.1}
TOP_M=${TOP_M:-64}
SINK_EPS=${SINK_EPS:-0.05}
SINK_ITERS=${SINK_ITERS:-5}
ETA_SEM=${ETA_SEM:-0.05}
TIES_DENSITY=${TIES_DENSITY:-0.2}
TIES_LAMBDA=${TIES_LAMBDA:-1.0}
RKL_POOL=${RKL_POOL:-experts}
P2_INIT=${P2_INIT:-merged}
RKL_BETA=${RKL_BETA:-0.5}
RKL_SCHEDULE=${RKL_SCHEDULE:-linear}
EXPERT_TEMP=${EXPERT_TEMP:-1.0}
STUDENT_TEMP=${STUDENT_TEMP:-2}
SKIP_PREPARE=${SKIP_PREPARE:-0}
TRAIN_NUM=${TRAIN_NUM:--1}
DEV_NUM=${DEV_NUM:-1000}
TOTAL_ITERS=${TOTAL_ITERS:-}
export EVAL_EXTRA_ARGS=${EVAL_EXTRA_ARGS:-}

if [ $((BATCH % (GPUS * GRAD_ACC))) -ne 0 ]; then
    echo "BATCH=${BATCH} is not divisible by GPUS*GRAD_ACC=$((GPUS * GRAD_ACC))" >&2
    exit 1
fi
MICRO_BS=$((BATCH / GPUS / GRAD_ACC))

# ---- nothing leaves this machine
export OS_VDKL_NO_PUSH=1
export WANDB_DISABLED=True
export WANDB_MODE=disabled
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=""
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH=${ROOT}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CODE_BASE=HF

TRAIN_ROOT="results/gpt2/train"
REL="0.1B_1.5B#os_block/${PROTOCOL}_${RUN_NAME}"
RUN_DIR="${ROOT}/${TRAIN_ROOT}/${REL}"
P1_DIR="${RUN_DIR}/phase1"
CACHE="${RUN_DIR}/cache"
P2_DIR="${RUN_DIR}/phase2"
LOG_DIR="${RUN_DIR}/logs"
mkdir -p "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${LOG_DIR}"

TEACHER="${ROOT}/results/gpt2/train/sft/gpt2-xlarge/"
DATA_DIR="${ROOT}/processed_data/dolly/full/gpt2/"
LM_DATA_DIR=${LM_DATA_DIR:-"${ROOT}/processed_data/openwebtext/gpt2/512/10M/"}
DS_CONFIG="${ROOT}/configs/deepspeed/ds_config_zero1_bf16.json"
if [ "${PROTOCOL}" = "B" ]; then
    STUDENT_INIT="${ROOT}/results/gpt2/train/init/gpt2-base"
    P1_TYPE="adaptive-os-block"
    P2_TYPE="adaptive-os-p2"
    PROTOCOL_OPTS=(--lm-data-dir "${LM_DATA_DIR}" --student-gen --gen-num-beams 1 --gen-top-p 1.0
                   --init-threshold 0.0 --loss-eps 0.1 --capacity 1000)
elif [ "${PROTOCOL}" = "A" ]; then
    STUDENT_INIT="${ROOT}/checkpoints/gpt2-base"
    P1_TYPE="os-block"
    P2_TYPE="os-p2"
    PROTOCOL_OPTS=()
else
    echo "PROTOCOL must be A or B" >&2
    exit 1
fi

stage() { echo; echo "==================== [$(date '+%F %T')] $* ===================="; }

launch() {  # launch <port> <log> finetune options...
    local port=$1 log=$2
    shift 2
    torchrun --nproc_per_node "${GPUS}" --nnodes 1 --node_rank 0 \
        --master_addr localhost --master_port "${port}" \
        "${ROOT}/finetune.py" "$@" 2>&1 | tee -a "${log}"
}

# the WASD launcher's settings, shared by both training phases
COMMON=(
    --base-path "${ROOT}" --teacher-model-path "${TEACHER}" --ckpt-name gpt2-base --teacher-ckpt-name xlarge-sft
    --teacher-model-fp16 --n-gpu "${GPUS}" --model-type gpt2
    --data-dir "${DATA_DIR}" --num-workers 4 --dev-num "${DEV_NUM}" --train-num "${TRAIN_NUM}"
    --lr "${LR}" --batch-size "${MICRO_BS}" --gradient-accumulation-steps "${GRAD_ACC}"
    --warmup-iters 0 --lr-decay-style cosine --weight-decay 1e-2 --clip-grad 1.0 --kd-ratio 1.0
    --max-length 512 --max-prompt-length 256
    --do-train --do-valid --eval-gen --save-interval -1 --eval-interval -1 --log-interval 4 --mid-log-num -1
    --seed "${SEED}" --deepspeed --deepspeed_config "${DS_CONFIG}"
    --do-sample --top-k 0 --top-p 1.0 --temperature 1.0 --student-temp "${STUDENT_TEMP}"
    --resume --tqdm
    ${TOTAL_ITERS:+--total-iters "${TOTAL_ITERS}"}
    ${PROTOCOL_OPTS[@]+"${PROTOCOL_OPTS[@]}"}
)

echo "OS-VDKL block pipeline | protocol ${PROTOCOL} | run ${REL}"
echo "batch ${BATCH} = ${GPUS} GPU x ${MICRO_BS} x grad_acc ${GRAD_ACC} | lr ${LR} | phase 1 ${P1_EPOCHS} ep | phase 2 ${P2_EPOCHS} ep"
echo "experts K=${K} r=${RANK} alpha=${ALPHA} dropout=${LORA_DROPOUT} on ${TARGETS} of ${LAYERS}"
echo "phase 2: FKL(teacher) + ${RKL_BETA} (${RKL_SCHEDULE}) RKL(expert) | init ${P2_INIT} | RKL pool ${RKL_POOL}"

# ------------------------------------------------------------------ 0. data
if [ "${SKIP_PREPARE}" != "1" ]; then
    stage "0/6 download data and checkpoints (pull only)"
    python tools/os_block_prepare.py --protocol "${PROTOCOL}" 2>&1 | tee -a "${LOG_DIR}/0_prepare.log"
    python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab')]" || true
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ------------------------------------------------------------------ 1. phase 1
if [ ! -f "${P1_DIR}/.done" ]; then
    stage "1/6 phase 1: K=${K} block experts (${P1_EPOCHS} epochs, resumable)"
    launch "${PORT}" "${LOG_DIR}/1_phase1.log" "${COMMON[@]}" \
        --model-path "${STUDENT_INIT}" --save "${P1_DIR}" --epochs "${P1_EPOCHS}" \
        --eval-batch-size "${P1_EVAL_BS}" --type "${P1_TYPE}" \
        --os-block --os-num-branches "${K}" --os-lora-rank "${RANK}" --os-lora-alpha "${ALPHA}" \
        --os-lora-dropout "${LORA_DROPOUT}" --os-init-scale 0.02 \
        --os-block-layers "${LAYERS}" --os-block-targets "${TARGETS}" \
        --os-top-m "${TOP_M}" --os-sinkhorn-eps "${SINK_EPS}" --os-sinkhorn-iters "${SINK_ITERS}" \
        --os-lambda-local "${LAMBDA_LOCAL}" --os-mu-ortho "${MU_ORTHO}" --os-eta-sem "${ETA_SEM}" \
        --os-teacher-temp 1.0
    test -f "${P1_DIR}/final/os_block_lora.pt"
    touch "${P1_DIR}/.done"
else
    stage "1/6 phase 1 already finished"
fi

# ------------------------------------------------------------------ 2. merge + cache
if [ ! -f "${CACHE}/.merged" ]; then
    stage "2/6 fold experts + TIES merge into plain GPT-2 checkpoints"
    P1_BEST=$(python tools/find_best_ckpt.py "${P1_DIR}")
    echo "phase-1 checkpoint with the best validation ROUGE-L (best expert): step ${P1_BEST}"
    python tools/os_block_merge.py --phase1-ckpt "${P1_DIR}/${P1_BEST}" --out "${CACHE}" \
        --ties-density "${TIES_DENSITY}" --ties-lambda "${TIES_LAMBDA}" 2>&1 | tee -a "${LOG_DIR}/2_merge.log"
    echo "${P1_BEST}" > "${CACHE}/phase1_step.txt"
    touch "${CACHE}/.merged"
else
    stage "2/6 merged checkpoints already cached"
fi

# ------------------------------------------------------------------ 3. validation of the candidates
stage "3/6 validation ROUGE-L of each candidate (Dolly valid, 1000 examples)"
CANDIDATES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(list(m['experts'])+['merged_ties']))")
port=$((PORT + 1))
for name in ${CANDIDATES}; do
    out="${CACHE}/val/${name}"
    if [ -f "${out}/log.txt" ] && grep -q "test |" "${out}/log.txt"; then
        echo "${name}: cached"
        continue
    fi
    mkdir -p "${out}"
    launch "${port}" "${LOG_DIR}/3_val_${name}.log" \
        --base-path "${ROOT}" --model-path "${CACHE}/${name}" --ckpt-name gpt2-base --n-gpu "${GPUS}" \
        --model-type gpt2 --data-dir "${DATA_DIR}" --num-workers 2 --dev-num "${DEV_NUM}" \
        --eval-batch-size "${EVAL_BS}" --max-length 512 --max-prompt-length 256 \
        --do-eval --eval-gen --save "${out}" --seed "${SEED}" --type os-val \
        --deepspeed --deepspeed_config "${DS_CONFIG}" \
        --do-sample --top-k 0 --top-p 1.0 --temperature 1.0
    port=$((port + 1))
done
python tools/os_block_select.py --cache "${CACHE}" --pool "${RKL_POOL}" --student-init "${P2_INIT}" \
    --sft-init "${STUDENT_INIT}" 2>&1 | tee -a "${LOG_DIR}/3_select.log"
RKL_TARGET=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['rkl_target_path'])")
P2_MODEL=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['student_init_path'])")

# ------------------------------------------------------------------ 4. phase 2
if [ ! -f "${P2_DIR}/.done" ]; then
    stage "4/6 phase 2: FKL(teacher) + beta RKL(${RKL_TARGET##*/}) (${P2_EPOCHS} epochs, resumable)"
    launch "$((PORT + 20))" "${LOG_DIR}/4_phase2.log" "${COMMON[@]}" \
        --model-path "${P2_MODEL}" --save "${P2_DIR}" --epochs "${P2_EPOCHS}" \
        --eval-batch-size "${EVAL_BS}" --type "${P2_TYPE}" \
        --expert-model-path "${RKL_TARGET}" --expert-rkl-coef "${RKL_BETA}" \
        --expert-rkl-schedule "${RKL_SCHEDULE}" --expert-temp "${EXPERT_TEMP}"
    test -f "${P2_DIR}/final/config.json"
    touch "${P2_DIR}/.done"
else
    stage "4/6 phase 2 already finished"
fi

# ------------------------------------------------------------------ 5. evaluation (same protocol as WASD)
P2_BEST=$(python tools/find_best_ckpt.py "${P2_DIR}")
SUMMARY="${ROOT}/results/gpt2/eval_main/_summary/$(echo "${REL}/phase2" | tr '/' '_')#${P2_BEST}.txt"
if [ ! -f "${SUMMARY}" ]; then
    stage "5/6 evaluate phase-2 step ${P2_BEST}: 5 benchmarks x seeds 10..50"
    bash scripts/gpt2/eval/run_eval.sh "${REL}/phase2/${P2_BEST}" "$((PORT + 30))" 2>&1 | tee -a "${LOG_DIR}/5_eval.log"
else
    stage "5/6 evaluation already summarized"
fi
test -f "${SUMMARY}"

# ------------------------------------------------------------------ 6. report
stage "6/6 comparison with WASD"
python tools/os_block_report.py --protocol "${PROTOCOL}" --out "${RUN_DIR}/report" \
    --run "OS-VDKL 2-phase (${PROTOCOL}_${RUN_NAME})=${SUMMARY}"
echo "report: ${RUN_DIR}/report.md"
echo "selection: ${CACHE}/selection.json | merge manifest: ${CACHE}/manifest.json"
