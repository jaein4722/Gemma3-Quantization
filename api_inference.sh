#!/usr/bin/env bash

# ===== 설정 변수 (필요시 수정) =====
MODEL="gemma3-vlm-qlora"
QUESTION="자동차 번호판이 무엇인가요?"
DATA_PATH="."
IMG_DIR="images/DYIOT-licenseNum_v2/images"
OUT_DIR="outputs/gemma_api_DYIOT_licenseNum_system"
MAX_TOKENS=100
TEMPERATURE=0.0

# 추론 실행
echo ""
echo "추론 시작..."
python3 "$(dirname "$0")/api_inference.py" \
    --question "$QUESTION" \
    --data_path "$DATA_PATH" \
    --img_dir "$IMG_DIR" \
    --out_dir "$OUT_DIR" \
    --model "$MODEL" \
    --max_tokens "$MAX_TOKENS" \
    --temperature "$TEMPERATURE" \
    --use_system

python3 "$(dirname "$0")/make_csv_report.py" \
    --pred_json "$OUT_DIR/results.json" \
    --out_csv "$OUT_DIR/report.csv" \
    --plot