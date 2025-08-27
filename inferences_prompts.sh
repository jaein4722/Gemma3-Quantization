#!/bin/bash
# Gemma inference 실행 스크립트 - 다중 프롬프트 자동 테스트

# 기본 설정
export CUDA_VISIBLE_DEVICES=0,1,2,3,4
DATA_PATH="."
IMG_DIR="images/easy"
BASE_OUT_DIR="outputs/gemma"
BATCH_SIZE=4
QUANT="fp16"
PROMPTS_FILE="prompts.txt"

# 색상 출력을 위한 함수
print_color() {
    local color=$1
    local message=$2
    case $color in
        "red") echo -e "\033[31m$message\033[0m" ;;
        "green") echo -e "\033[32m$message\033[0m" ;;
        "yellow") echo -e "\033[33m$message\033[0m" ;;
        "blue") echo -e "\033[34m$message\033[0m" ;;
        "purple") echo -e "\033[35m$message\033[0m" ;;
        "cyan") echo -e "\033[36m$message\033[0m" ;;
        *) echo "$message" ;;
    esac
}

# prompts.txt에서 프롬프트 읽기 함수
read_prompts() {
    local prompts_file=$1
    local prompts=()
    local current_prompt=""
    local line_count=0
    
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ -z "$line" ]]; then
            # 빈 줄을 만나면 현재 프롬프트를 배열에 추가
            if [[ -n "$current_prompt" ]]; then
                prompts+=("$current_prompt")
                current_prompt=""
            fi
        else
            # 빈 줄이 아니면 현재 프롬프트에 추가
            if [[ -n "$current_prompt" ]]; then
                current_prompt="$current_prompt"$'\n'"$line"
            else
                current_prompt="$line"
            fi
        fi
        ((line_count++))
    done < "$prompts_file"
    
    # 마지막 프롬프트 추가 (파일 끝에 빈 줄이 없는 경우)
    if [[ -n "$current_prompt" ]]; then
        prompts+=("$current_prompt")
    fi
    
    # 전역 배열에 저장
    for i in "${!prompts[@]}"; do
        PROMPT_ARRAY[$i]="${prompts[$i]}"
    done
    
    return ${#prompts[@]}
}

# 프롬프트 배열 선언
declare -a PROMPT_ARRAY

# 프롬프트 파일 존재 확인
if [[ ! -f "$PROMPTS_FILE" ]]; then
    print_color "red" "❌ 오류: $PROMPTS_FILE 파일을 찾을 수 없습니다."
    exit 1
fi

print_color "blue" "📋 프롬프트 파일에서 프롬프트들을 읽어오는 중..."
read_prompts "$PROMPTS_FILE"
prompt_count=$?

print_color "green" "✅ 총 $prompt_count 개의 프롬프트를 발견했습니다."

# 베이스 출력 디렉토리 생성
mkdir -p "$BASE_OUT_DIR"

# 전체 결과를 저장할 배열
declare -a RESULTS_FILES

print_color "cyan" "🚀 다중 프롬프트 테스트 시작..."
echo "=================================================="

# 각 프롬프트에 대해 테스트 실행
for i in "${!PROMPT_ARRAY[@]}"; do
    prompt_num=$((i + 1))
    current_prompt="${PROMPT_ARRAY[$i]}"
    out_dir="$BASE_OUT_DIR/prompt_$prompt_num"
    
    print_color "yellow" "🔄 프롬프트 $prompt_num/$prompt_count 테스트 중..."
    echo "출력 디렉토리: $out_dir"
    echo "프롬프트 미리보기: ${current_prompt:0:100}..."
    echo "--------------------------------------------------"
    
    # 출력 디렉토리 생성
    mkdir -p "$out_dir"
    
    # 현재 프롬프트를 임시 파일에 저장
    temp_prompt_file=$(mktemp)
    echo "$current_prompt" > "$temp_prompt_file"
    
    # inference 실행
    python "$(dirname "$0")/inference.py" \
        -q "$current_prompt" \
        --data_path "$DATA_PATH" \
        --img_dir "$IMG_DIR" \
        --out_dir "$out_dir" \
        --batch "$BATCH_SIZE" \
        --quant "$QUANT" \
        --multi_gpu
    
    # 임시 파일 삭제
    rm "$temp_prompt_file"
    
    # inference 결과 확인
    if [[ $? -eq 0 ]] && [[ -f "$out_dir/results.json" ]]; then
        print_color "green" "✅ 프롬프트 $prompt_num 테스트 완료"
        
        # CSV 보고서 생성
        python "$(dirname "$0")/make_csv_report.py" \
            --pred_json "$out_dir/results.json" \
            --out_csv "$out_dir/report_prompt_$prompt_num.csv"
        
        # 결과 파일 목록에 추가
        RESULTS_FILES+=("$out_dir/report_prompt_$prompt_num.csv")
        
        # 프롬프트 정보를 파일에 저장
        echo "$current_prompt" > "$out_dir/prompt.txt"
        
    else
        print_color "red" "❌ 프롬프트 $prompt_num 테스트 실패"
    fi
    
    echo "=================================================="
done

print_color "cyan" "📊 최종 결과 정리 중..."

# 통합 보고서 생성
final_report="$BASE_OUT_DIR/final_comparison_report.md"
echo "# 다중 프롬프트 테스트 결과 비교" > "$final_report"
echo "테스트 일시: $(date '+%Y-%m-%d %H:%M:%S')" >> "$final_report"
echo "총 테스트된 프롬프트 수: $prompt_count" >> "$final_report"
echo "" >> "$final_report"

for i in "${!PROMPT_ARRAY[@]}"; do
    prompt_num=$((i + 1))
    out_dir="$BASE_OUT_DIR/prompt_$prompt_num"
    
    echo "## 프롬프트 $prompt_num" >> "$final_report"
    echo "\`\`\`" >> "$final_report"
    echo "${PROMPT_ARRAY[$i]}" >> "$final_report"
    echo "\`\`\`" >> "$final_report"
    echo "" >> "$final_report"
    
    if [[ -f "$out_dir/report_prompt_$prompt_num.csv" ]]; then
        echo "- 결과 파일: \`$out_dir/report_prompt_$prompt_num.csv\`" >> "$final_report"
        echo "- JSON 결과: \`$out_dir/results.json\`" >> "$final_report"
    else
        echo "- ❌ 테스트 실패" >> "$final_report"
    fi
    echo "" >> "$final_report"
done

echo "---" >> "$final_report"
echo "생성된 파일들:" >> "$final_report"
for file in "${RESULTS_FILES[@]}"; do
    echo "- $file" >> "$final_report"
done

print_color "green" "🎉 모든 프롬프트 테스트 완료!"
print_color "blue" "📄 최종 보고서: $final_report"
print_color "blue" "📁 결과 디렉토리: $BASE_OUT_DIR"

# 결과 요약 출력
echo ""
print_color "purple" "=== 테스트 결과 요약 ==="
successful_tests=0
for i in "${!PROMPT_ARRAY[@]}"; do
    prompt_num=$((i + 1))
    out_dir="$BASE_OUT_DIR/prompt_$prompt_num"
    if [[ -f "$out_dir/results.json" ]]; then
        print_color "green" "✅ 프롬프트 $prompt_num: 성공"
        ((successful_tests++))
    else
        print_color "red" "❌ 프롬프트 $prompt_num: 실패"
    fi
done

echo ""
print_color "cyan" "성공: $successful_tests/$prompt_count"
print_color "cyan" "결과 파일들이 $BASE_OUT_DIR 디렉토리에 저장되었습니다."