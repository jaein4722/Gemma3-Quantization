#!/bin/bash
# Gemma inference 실행 스크립트

# 기본 설정
export CUDA_VISIBLE_DEVICES=0,1,2,3
#QUESTION="이 이미지에는 차량과 그 번호판이 있습니다. 번호판의 숫자와 문자를 정확히 읽어주세요. 다른 출력은 하지 말고, 오직 지역명과 번호만, 띄어쓰기 없이 정확히 읽어주세요."
QUESTION="자동차 번호판이 무엇인가요?"
DATA_PATH="."
EASY_IMG_DIR="images/easy/이미지데이터_Easy"
HARD_IMG_DIR="images/hard/이미지데이터_Hard"
FALSE_IMG_DIR="images/false_images"
OUT_DIR="outputs/gemma_qlora"
BATCH_SIZE=4
QUANT="4bit"
LORA_MODEL="Gemma/gemma3-vlm-qlora-original-20250730_164121"

# 실행
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --model_id "google/gemma-3-12b-pt" \
    --data_path "$DATA_PATH" \
    --img_dir "$EASY_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --lora_model "$LORA_MODEL" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_easy.csv

python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --model_id "google/gemma-3-12b-pt" \
    --data_path "$DATA_PATH" \
    --img_dir "$HARD_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --lora_model "$LORA_MODEL" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_hard.csv

python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --model_id "google/gemma-3-12b-pt" \
    --data_path "$DATA_PATH" \
    --img_dir "$FALSE_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --lora_model "$LORA_MODEL" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_falses.csv