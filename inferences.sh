#!/bin/bash
# Gemma inference 실행 스크립트

# 기본 설정
export CUDA_VISIBLE_DEVICES=0,1,2,3
QUESTION="이 이미지에는 차량과 그 번호판이 있습니다. 번호판의 숫자와 문자를 정확히 읽어주세요. 다른 출력은 하지 말고, 오직 지역명과 번호만, 띄어쓰기 없이 정확히 읽어주세요."
DATA_PATH="."
EASY_IMG_DIR="images/easy/이미지데이터_Easy"
HARD_IMG_DIR="images/hard/이미지데이터_Hard"
FALSE_IMG_DIR="images/false_images"
OUT_DIR="outputs/gemma"
BATCH_SIZE=4
QUANT="4bit"

# Easy
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$EASY_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json outputs/gemma/results.json \
    --out_csv outputs/gemma/report_easy.csv

# Hard
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$HARD_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json outputs/gemma/results.json \
    --out_csv outputs/gemma/report_hard.csv

# Falses
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$FALSE_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --multi_gpu

python "$(dirname "$0")/make_csv_report.py" \
    --pred_json outputs/gemma/results.json \
    --out_csv outputs/gemma/report_falses.csv