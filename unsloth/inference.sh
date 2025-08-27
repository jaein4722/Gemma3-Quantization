#!/bin/bash
# Gemma inference 실행 스크립트

# 기본 설정
export CUDA_VISIBLE_DEVICES=6,7
QUESTION="자동차 번호판이 무엇인가요?"
DATA_PATH="."
IMG_DIR="images/all_change2"
OUT_DIR="outputs/gemma_unsloth_qlora"
BATCH_SIZE=4
QUANT="4bit"
LORA_MODEL="Gemma/unsloth/unsloth-gemma3-vlm-qlora-20250722_184258"

# 실행
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --model_id "unsloth/gemma-3-12b-pt-unsloth-bnb-4bit" \
    --data_path "$DATA_PATH" \
    --img_dir "$IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --lora_model "$LORA_MODEL" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/../make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_falses.csv