#!/bin/bash

# Unsloth Gemma 3 VLM DeepSpeed QLoRA 훈련 스크립트
# - finetune_pt_lora.sh와 동일한 구조로 unsloth 최적화 적용

set -e

echo "🚀 Unsloth Gemma 3 VLM DeepSpeed QLoRA 훈련 시작"
echo "=================================================="

# GPU 설정 (유일하게 수정 필요한 부분)
GPU_DEVICES=${GPU_DEVICES:-"0,1,2,3"}

# GPU 설정 자동 계산
export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
GPU_INDICES="localhost:$GPU_DEVICES"
NUM_GPUS=$(echo "$GPU_DEVICES" | tr ',' '\n' | wc -l)

# 메모리 최적화 환경변수
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false

export UNSLOTH_DISABLE_RL_PATCH=1
export UNSLOTH_FORCE_COMPILE_RANK=-1

# 기본 설정 (VLM 지원)
MODEL_NAME=${MODEL_NAME:-"unsloth/gemma-3-12b-pt-unsloth-bnb-4bit"}
PROCESSOR_NAME=${PROCESSOR_NAME:-"unsloth/gemma-3-12b-it"}  # VLM용 프로세서
DS_CONFIG=${DS_CONFIG:-"./ds_config_zero2_qlora.json"}  # Unsloth는 자체 최적화 사용, 필요시만 DeepSpeed
OUTPUT_DIR=${OUTPUT_DIR:-"./unsloth-gemma3-vlm-qlora-$(date +%Y%m%d_%H%M%S)"}

# 데이터 경로 설정 (VLM 지원)
DATA_PATH=${DATA_PATH:-"../../images"}  # 상위 디렉토리 (images 폴더와 dataset 폴더 포함)
DATASET_PATH=${DATASET_PATH:-"original_data_sampled_labels.json"}

# 사용자 설정 가능한 하이퍼파라미터 (환경변수로 오버라이드 가능)
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUMULATION=${GRAD_ACCUMULATION:-8}  # VLM 기본값
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-512}
EPOCHS=${EPOCHS:-1}  # Unsloth는 빠른 수렴
LEARNING_RATE=${LEARNING_RATE:-2e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.001}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}

# LoRA 설정
LORA_RANK=${LORA_RANK:-64}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}

# 양자화 설정 (VLM 기본값)
QUANTIZATION=${QUANTIZATION:-"4bit"}  # Unsloth 기본적으로 4bit 사용
QUANT_TYPE=${QUANT_TYPE:-"nf4"}  # nf4, fp4
DOUBLE_QUANT=${DOUBLE_QUANT:-"true"}

# 평가 및 저장 설정
SAVE_STRATEGY=${SAVE_STRATEGY:-"steps"}
SAVE_STEPS=${SAVE_STEPS:-50}
EVAL_STRATEGY=${EVAL_STRATEGY:-"steps"}
EVAL_STEPS=${EVAL_STEPS:-50}
LOGGING_STEPS=${LOGGING_STEPS:-5}

# 샘플 수 제한 (디버깅용)
NUM_SAMPLES=${NUM_SAMPLES:--1}  # -1은 전체

MERGE_MODEL=${MERGE_MODEL:-"true"}

# Unsloth 특화 설정
USE_FLASH_ATTENTION=${USE_FLASH_ATTENTION:-"true"}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-"true"}

echo "📋 Unsloth VLM 훈련 설정:"
echo "  - 모델: ${MODEL_NAME}"
echo "  - 프로세서: ${PROCESSOR_NAME}"
echo "  - GPU: ${GPU_DEVICES} (${NUM_GPUS}개)"
echo "  - 양자화: ${QUANTIZATION} (${QUANT_TYPE})"
echo "  - 데이터 경로: ${DATA_PATH}"
echo "  - 데이터셋: ${DATASET_PATH}"
echo "  - 출력 디렉토리: ${OUTPUT_DIR}"
echo "  - 효과적 배치 크기: ${BATCH_SIZE} x ${GRAD_ACCUMULATION} x ${NUM_GPUS} = $(($BATCH_SIZE * $GRAD_ACCUMULATION * $NUM_GPUS))"
echo "  - 에포크: ${EPOCHS}, 학습률: ${LEARNING_RATE}"
echo "  - LoRA rank: ${LORA_RANK}, alpha: ${LORA_ALPHA}"
echo "  - 샘플 수: ${NUM_SAMPLES} (-1은 전체)"
echo "  - Flash Attention: ${USE_FLASH_ATTENTION}"
echo "  - DeepSpeed 설정: ${DS_CONFIG:-"Unsloth 자체 최적화 사용"}"
echo ""

# GPU 상태 확인
echo "🔍 GPU 상태:"
if command -v nvidia-smi &> /dev/null; then
    GPU_PATTERN="^($(echo "$GPU_DEVICES" | tr ',' '|'))(,|$)"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits | grep -E "$GPU_PATTERN" || nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits
else
    echo "  nvidia-smi를 찾을 수 없습니다."
fi
echo ""

# 훈련 실행 명령어 구성
TRAIN_ARGS=(
    --model_name_or_path "$MODEL_NAME"
    --processor_name_or_path "$PROCESSOR_NAME"
    --data_path "$DATA_PATH"
    --dataset_path "$DATASET_PATH"
    --output_dir "$OUTPUT_DIR"
    --max_seq_length $MAX_SEQ_LENGTH
    --num_train_epochs $EPOCHS
    --per_device_train_batch_size $BATCH_SIZE
    --gradient_accumulation_steps $GRAD_ACCUMULATION
    --learning_rate $LEARNING_RATE
    --weight_decay $WEIGHT_DECAY
    --warmup_ratio $WARMUP_RATIO
    --logging_steps $LOGGING_STEPS
    --save_strategy $SAVE_STRATEGY
    --save_steps $SAVE_STEPS
    --eval_strategy $EVAL_STRATEGY
    --eval_steps $EVAL_STEPS
    --use_lora
    --lora_rank $LORA_RANK
    --lora_alpha $LORA_ALPHA
    --lora_dropout $LORA_DROPOUT
    --num_samples $NUM_SAMPLES
    --bf16
    --quantization $QUANTIZATION
    --quant_type $QUANT_TYPE
)

# 조건부 인수 추가
if [ "$DOUBLE_QUANT" = "true" ]; then
    TRAIN_ARGS+=(--double_quant)
fi

if [ "$USE_FLASH_ATTENTION" = "true" ]; then
    TRAIN_ARGS+=(--use_flash_attention)
fi

if [ "$TRUST_REMOTE_CODE" = "true" ]; then
    TRAIN_ARGS+=(--trust_remote_code)
fi

if [ -n "$DS_CONFIG" ] && [ "$DS_CONFIG" != "" ]; then
    TRAIN_ARGS+=(--deepspeed "$DS_CONFIG")
fi

if [ "$MERGE_MODEL" = "true" ]; then
    TRAIN_ARGS+=(--merge_model)
fi

# 훈련 실행
echo "🏋️ Unsloth VLM 훈련 시작..."
echo "=================================================="

# DeepSpeed 사용 여부에 따라 실행 방식 결정
if [ -n "$DS_CONFIG" ] && [ "$DS_CONFIG" != "" ] && [ "$NUM_GPUS" -gt 1 ]; then
    echo "🔧 DeepSpeed 분산 훈련 모드 (${NUM_GPUS}개 GPU)"
    deepspeed --include $GPU_INDICES \
        --master_port 29500 \
        finetune.py \
        "${TRAIN_ARGS[@]}"
elif [ "$NUM_GPUS" -gt 1 ]; then
    echo "🔧 Unsloth 다중 GPU 모드 (${NUM_GPUS}개 GPU)"
    echo "⚠️  주의: Unsloth는 현재 단일 GPU 최적화됨. 다중 GPU는 실험적 기능"
    python finetune.py "${TRAIN_ARGS[@]}"
else
    echo "🔧 Unsloth 단일 GPU 모드"
    python finetune.py "${TRAIN_ARGS[@]}"
fi

TRAIN_EXIT_CODE=$?

echo ""

# 훈련 결과 확인
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "✅ Unsloth VLM 훈련 완료!"
else
    echo "❌ 훈련 중 오류 발생 (종료 코드: $TRAIN_EXIT_CODE)"
    exit $TRAIN_EXIT_CODE
fi

# 결과 확인
if [ -d "$OUTPUT_DIR" ]; then
    echo "📁 모델 저장: ${OUTPUT_DIR} (크기: $(du -sh "$OUTPUT_DIR" 2>/dev/null | cut -f1 || echo "unknown"))"
    
    # 저장된 파일들 확인
    echo "📄 저장된 파일들:"
    if [ -d "$OUTPUT_DIR" ]; then
        ls -la "$OUTPUT_DIR" | head -10
    fi
    
    # Unsloth 모델 파일들 확인
    if [ -f "$OUTPUT_DIR/adapter_model.safetensors" ]; then
        echo "✅ LoRA 어댑터 모델: $(ls -lh "$OUTPUT_DIR/adapter_model.safetensors" 2>/dev/null | awk '{print $5}' || echo "확인불가")"
    fi
    
    # 병합된 모델 확인
    MERGED_DIR="${OUTPUT_DIR}_merged"
    if [ -d "$MERGED_DIR" ]; then
        echo "✅ 병합된 모델: ${MERGED_DIR} (크기: $(du -sh "$MERGED_DIR" 2>/dev/null | cut -f1 || echo "unknown"))"
    fi
    
else
    echo "❌ 출력 디렉토리를 찾을 수 없습니다: $OUTPUT_DIR"
    exit 1
fi

echo ""
echo "🎉 Unsloth VLM 훈련 완료!"
echo "📋 다음 단계:"
echo "   1. 추론 테스트:"
echo "      python inference.py --model_path ${OUTPUT_DIR}_merged"
echo "   2. 또는 LoRA 어댑터 사용:"
echo "      python inference.py --model_path $MODEL_NAME --lora_adapter $OUTPUT_DIR"
echo "   3. 환경변수 설정 예시:"
echo "      export GPU_DEVICES=\"0,1,2,3\""
echo "      export BATCH_SIZE=2"
echo "      export EPOCHS=3"
echo "      export LEARNING_RATE=1e-4"
echo "==================================================" 