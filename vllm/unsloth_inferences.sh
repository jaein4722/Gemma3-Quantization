#!/bin/bash
# vLLM Gemma inference 실행 스크립트

# 기본 설정
export CUDA_VISIBLE_DEVICES=0,1,2,3
QUESTION="자동차 번호판이 무엇인가요?"
DATA_PATH="."
EASY_IMG_DIR="images/easy/이미지데이터_Easy"
HARD_IMG_DIR="images/hard/이미지데이터_Hard"
FALSE_IMG_DIR="images/false_images"
OUT_DIR="outputs/gemma_vllm_unsloth_qlora_merged"
BATCH_SIZE=4
QUANT="bf16"
TENSOR_PARALLEL_SIZE=4
MODEL_ID="/home/lji/OCR/Gemma/unsloth/unsloth-gemma3-vlm-original-merged-20250730_225238"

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