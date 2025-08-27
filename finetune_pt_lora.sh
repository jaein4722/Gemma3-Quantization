#!/bin/bash

# Gemma 3 VLM DeepSpeed QLoRA 훈련 스크립트
# - 이미지와 텍스트를 함께 처리하는 Vision-Language Model 학습 지원

set -e

echo "🚀 Gemma 3 VLM DeepSpeed QLoRA 훈련 시작"
echo "=================================================="

# GPU 설정 (유일하게 수정 필요한 부분)
GPU_DEVICES="1,2,3,4"

# GPU 설정 자동 계산
export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
GPU_INDICES="localhost:$GPU_DEVICES"
NUM_GPUS=$(echo "$GPU_DEVICES" | tr ',' '\n' | wc -l)

# 메모리 최적화 환경변수
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false

# 기본 설정 (VLM 지원)
MODEL_NAME="google/gemma-3-12b-pt"
PROCESSOR_NAME="google/gemma-3-12b-it"  # VLM용 프로세서
DS_CONFIG="ds_config_zero3_qlora.json"  # 기본적으로 ZeRO-3 사용
OUTPUT_DIR="./gemma3-vlm-qlora-$(date +%Y%m%d_%H%M%S)"

# 데이터 경로 설정 (VLM 지원)
DATA_PATH=${DATA_PATH:-"../images"}  # 상위 디렉토리 (images 폴더와 dataset 폴더 포함)
DATASET_PATH=${DATASET_PATH:-"250807_labels.json"}

# 사용자 설정 가능한 하이퍼파라미터 (환경변수로 오버라이드 가능)
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUMULATION=${GRAD_ACCUMULATION:-8}  # VLM 기본값
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-512}
EPOCHS=${EPOCHS:-3}  # VLM 기본값
LEARNING_RATE=${LEARNING_RATE:-2e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.001}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}

# LoRA 설정
LORA_RANK=${LORA_RANK:-64}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}

# 양자화 설정 (VLM 기본값)
QUANTIZATION=${QUANTIZATION:-"4bit"}  # none, 4bit, 8bit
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

MERGE_MODEL=${MERGE_MODEL:-"false"}

echo "📋 VLM 훈련 설정:"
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
echo ""

# GPU 상태 확인
echo "🔍 GPU 상태:"
GPU_PATTERN="^($(echo "$GPU_DEVICES" | tr ',' '|'))(,|$)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits | grep -E "$GPU_PATTERN"
echo ""

# Python 환경 및 데이터셋 확인
echo "🐍 Python 환경: $(python --version | cut -d' ' -f2), DeepSpeed: $(python -c 'import deepspeed; print(deepspeed.__version__)')"

# 데이터셋 존재 여부 확인
FULL_DATASET_PATH="${DATA_PATH}/${DATASET_PATH}"
if [ -f "$FULL_DATASET_PATH" ]; then
    DATASET_SIZE=$(wc -l < "$FULL_DATASET_PATH")
    echo "✅ 데이터셋: $FULL_DATASET_PATH (${DATASET_SIZE} 줄)"
else
    echo "❌ 데이터셋을 찾을 수 없습니다: $FULL_DATASET_PATH"
    exit 1
fi

echo "✅ DeepSpeed 설정: $DS_CONFIG"
echo ""

# 훈련 실행 
echo "🏋️ VLM DeepSpeed 훈련 시작..."
echo "=================================================="

# Double quantization 플래그 처리
DOUBLE_QUANT_FLAG=""
if [ "$DOUBLE_QUANT" = "true" ]; then
    DOUBLE_QUANT_FLAG="--double_quant"
fi

MERGE_MODEL_FLAG=""
if [ "$MERGE_MODEL" = "true" ]; then
    MERGE_MODEL_FLAG="--merge_model"
fi

deepspeed --include $GPU_INDICES \
    --master_port 29500 \
    finetune_pt_lora.py \
    --model_name_or_path "$MODEL_NAME" \
    --processor_name_or_path "$PROCESSOR_NAME" \
    --use_flash_attention \
    --trust_remote_code \
    --data_path "$DATA_PATH" \
    --dataset_path "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --deepspeed "$DS_CONFIG" \
    --max_seq_length $MAX_SEQ_LENGTH \
    --num_train_epochs $EPOCHS \
    --per_device_train_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUMULATION \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --warmup_ratio $WARMUP_RATIO \
    --logging_steps $LOGGING_STEPS \
    --save_strategy $SAVE_STRATEGY \
    --save_steps $SAVE_STEPS \
    --eval_strategy $EVAL_STRATEGY \
    --eval_steps $EVAL_STEPS \
    --use_lora \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --num_samples $NUM_SAMPLES \
    --bf16 \
    --quantization $QUANTIZATION \
    --quant_type $QUANT_TYPE \
    $DOUBLE_QUANT_FLAG \
    $MERGE_MODEL_FLAG

echo ""
echo "✅ VLM 훈련 완료!"

# 결과 확인
if [ -d "$OUTPUT_DIR" ]; then
    echo "📁 모델 저장: ${OUTPUT_DIR} (크기: $(du -sh "$OUTPUT_DIR" | cut -f1))"
    
    # 저장된 파일들 확인
    echo "📄 저장된 파일들:"
    ls -la "$OUTPUT_DIR" | head -10
    
    # adapter_model.safetensors 확인
    if [ -f "$OUTPUT_DIR/adapter_model.safetensors" ]; then
        echo "✅ LoRA 어댑터 모델 저장됨: $(ls -lh "$OUTPUT_DIR/adapter_model.safetensors" | awk '{print $5}')"
    fi
else
    echo "❌ 출력 디렉토리를 찾을 수 없습니다."
    exit 1
fi

echo ""
echo "🎉 VLM 훈련 완료! 추론 테스트를 위해 inference.py를 사용하세요:"
echo "   python inference.py --lora_model $OUTPUT_DIR"
echo "==================================================" 