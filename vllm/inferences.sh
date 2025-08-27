#!/bin/bash
# vLLM Gemma inference 실행 스크립트

# 기본 설정
export CUDA_VISIBLE_DEVICES=0,1,2,3
QUESTION="이 이미지에는 차량과 그 번호판이 있습니다. 번호판의 숫자와 문자를 정확히 읽어주세요. 다른 출력은 하지 말고, 오직 지역명과 번호만, 띄어쓰기 없이 정확히 읽어주세요."
DATA_PATH="."
EASY_IMG_DIR="images/easy/이미지데이터_Easy"
HARD_IMG_DIR="images/hard/이미지데이터_Hard"
FALSE_IMG_DIR="images/false_images"
OUT_DIR="outputs/gemma_vllm"
BATCH_SIZE=4
QUANT="bf16"
TENSOR_PARALLEL_SIZE=4
MODEL_ID="google/gemma-3-12b-it"

# 실행
python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$EASY_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --model_id "$MODEL_ID" \
    --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
    --gpu_memory_utilization 0.90 \
    --max_new_tokens 100 \
    --temperature 0.0

python "$(dirname "$0")/../make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_easy.csv 

python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$HARD_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --model_id "$MODEL_ID" \
    --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
    --gpu_memory_utilization 0.90 \
    --max_new_tokens 100 \
    --temperature 0.0

python "$(dirname "$0")/../make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_hard.csv 

python "$(dirname "$0")/inference.py" \
    -q "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$FALSE_IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --batch "$BATCH_SIZE" \
    --quant "$QUANT" \
    --model_id "$MODEL_ID" \
    --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
    --gpu_memory_utilization 0.90 \
    --max_new_tokens 100 \
    --temperature 0.0

python "$(dirname "$0")/../make_csv_report.py" \
    --pred_json "$OUT_DIR"/results.json \
    --out_csv "$OUT_DIR"/report_falses.csv 