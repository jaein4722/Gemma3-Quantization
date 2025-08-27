# Unsloth를 이용한 Gemma 3 VLM 파인튜닝 및 추론

이 디렉토리는 [Unsloth](https://github.com/unslothai/unsloth)를 사용하여 Gemma 3 VLM 모델을 빠르고 효율적으로 파인튜닝하고 추론하는 스크립트들을 포함합니다.

## 개요

- **`finetune.py`**: Unsloth를 사용한 VLM 파인튜닝 스크립트
- **`inference.py`**: Unsloth로 파인튜닝된 모델을 사용한 추론 스크립트
- **`run_finetune.sh`**: 파인튜닝 실행 편의 스크립트
- **`run_inference.sh`**: 추론 실행 편의 스크립트

## 주요 장점

### Unsloth의 장점
- ⚡ **2배 빠른 학습 속도**
- 💾 **60% 적은 메모리 사용**
- 🎯 **동일한 정확도 보장**
- 🛠️ **간편한 사용법**

### 기존 구현 대비 개선점
- `finetune_pt_lora.py`의 견고한 데이터셋 처리 로직 유지
- `inference.py`의 배치 처리 및 결과 저장 기능 유지
- Unsloth의 최적화된 학습 및 추론 활용

## 설치 요구사항

```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps xformers trl peft accelerate bitsandbytes
```

## 사용법

### 1. 파인튜닝

#### 기본 실행
```bash
./run_finetune.sh
```

#### 커스텀 설정
```bash
./run_finetune.sh "unsloth/gemma-3-12b-pt" "../images" "finetuning_labels.json" "./my_model" 200
```

#### 직접 Python 실행
```bash
python finetune.py \
    --model_name "unsloth/gemma-3-12b-pt" \
    --data_path "../images" \
    --dataset_path "finetuning_labels.json" \
    --output_dir "./gemma3-unsloth-vlm" \
    --max_steps 100 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --r 16 \
    --lora_alpha 16
```

### 2. 추론

#### 기본 실행
```bash
./run_inference.sh
```

#### 커스텀 설정
```bash
./run_inference.sh "./my_model_merged" "번호판을 읽어주세요: {번호}" "../.." "images" "../outputs/my_results"
```

#### 직접 Python 실행
```bash
python inference.py \
    --model_path "./gemma3-unsloth-vlm_merged" \
    --question "이 이미지에서 자동차 번호판 '{번호}'을 읽어주세요." \
    --data_path "../.." \
    --img_dir "images" \
    --out_dir "../outputs/unsloth" \
    --temperature 0.7 \
    --max_new_tokens 128
```

## 파라미터 설명

### 파인튜닝 파라미터

#### 모델 설정
- `--model_name`: 사용할 Unsloth 모델 ([지원 모델 목록](https://huggingface.co/unsloth/models?search=gemma-3))
- `--load_in_4bit`: 4비트 양자화 사용 (기본값: True)
- `--use_gradient_checkpointing`: 그래디언트 체크포인트 (기본값: True)

#### 데이터 설정
- `--data_path`: 데이터셋과 이미지가 있는 경로
- `--dataset_path`: JSON 데이터셋 파일명
- `--num_samples`: 사용할 샘플 수 (-1은 전체)
- `--validation_split`: 검증 데이터 비율 (기본값: 0.1)

#### 훈련 설정
- `--max_steps`: 최대 훈련 스텝
- `--per_device_train_batch_size`: 배치 크기 (기본값: 1)
- `--gradient_accumulation_steps`: 그래디언트 누적 (기본값: 4)
- `--learning_rate`: 학습률 (기본값: 2e-4)
- `--max_seq_length`: 최대 시퀀스 길이 (기본값: 2048)

#### LoRA 설정
- `--r`: LoRA rank (기본값: 16)
- `--lora_alpha`: LoRA alpha (기본값: 16)
- `--lora_dropout`: LoRA dropout (기본값: 0.05)

### 추론 파라미터

#### 모델 설정
- `--model_path`: 훈련된 모델 경로
- `--lora_adapter`: LoRA 어댑터 경로 (선택적)

#### 생성 설정
- `--max_new_tokens`: 최대 생성 토큰 수 (기본값: 128)
- `--temperature`: 생성 온도 (기본값: 1.0)
- `--top_p`: Top-p 샘플링 (기본값: 0.95)
- `--top_k`: Top-k 샘플링 (기본값: 64)
- `--system_prompt`: 시스템 프롬프트

#### 기타 설정
- `--use_streamer`: 실시간 텍스트 출력
- `--seed`: 랜덤 시드 (기본값: 42)

## 데이터셋 형식

JSON 파일은 다음 형식이어야 합니다:

```json
[
    {
        "image_path": "images/sample1.jpg",
        "question": "이 이미지에서 자동차 번호판을 읽어주세요.",
        "answer": "12가3456"
    },
    {
        "image_path": "images/sample2.jpg", 
        "question": "번호판을 읽어주세요.",
        "answer": "서울78바9012"
    }
]
```

## 출력 결과

### 파인튜닝 결과
- `{output_dir}/`: LoRA 어댑터 모델
- `{output_dir}_merged/`: 병합된 완전한 모델 (추론용)

### 추론 결과
- `results.csv`: CSV 형식 결과
- `results.json`: JSON 형식 결과

예시:
```csv
image,answer
20211005_164818_30너7496.jpg,30너7496
20211005_164920_12가3456.jpg,12가3456
```

## 성능 비교

| 방법 | 학습 속도 | 메모리 사용량 | GPU 호환성 |
|------|-----------|--------------|-----------|
| 기존 방법 | 기준 | 기준 | RTX 4090+ |
| **Unsloth** | **2배 빠름** | **60% 절약** | **RTX 3060+** |

## 문제 해결

### 1. CUDA 메모리 부족
```bash
# 배치 크기 줄이기
--per_device_train_batch_size 1
--gradient_accumulation_steps 8

# 시퀀스 길이 줄이기
--max_seq_length 1024
```

### 2. 모델 로드 실패
```bash
# 지원하는 Unsloth 모델인지 확인
# https://huggingface.co/unsloth/models?search=gemma-3

# 또는 커스텀 모델 경로 사용
--model_name "./your_model_path"
```

### 3. 데이터셋 로드 오류
```bash
# 경로 확인
ls ../images/finetuning_labels.json
ls ../images/sample_image.jpg

# 절대 경로 사용
--data_path "/absolute/path/to/images"
```

### 4. 추론 결과 이상
```bash
# temperature 조정 (낮을수록 더 확정적)
--temperature 0.1

# 시스템 프롬프트 변경
--system_prompt "You are a precise Korean license plate reader."
```

## 고급 사용법

### 1. 커스텀 LoRA 설정
```bash
python finetune.py \
    --r 32 \
    --lora_alpha 64 \
    --lora_dropout 0.1 \
    --finetune_vision_layers \
    --finetune_language_layers
```

### 2. 다중 GPU 추론 (예정)
```bash
# 현재 버전에서는 단일 GPU만 지원
# 다중 GPU 지원은 향후 추가 예정
```

### 3. 배치 추론 최적화
```bash
# 현재는 순차 처리 (배치=1)
# GPU 메모리가 충분하면 배치 크기 증가 가능
--batch 4
```

## 라이선스 및 인용

이 구현은 다음 프로젝트들을 기반으로 합니다:
- [Unsloth](https://github.com/unslothai/unsloth) - 고속 LLM 파인튜닝
- [Transformers](https://github.com/huggingface/transformers) - HuggingFace 모델
- [TRL](https://github.com/huggingface/trl) - 강화학습 라이브러리

---

**참고사항**: 
- 공용 서버 환경에서는 GPU 리소스를 절약하여 사용하세요 [[memory:3291670]]
- VLM 특성상 이미지 처리 오류 시 fallback 없이 명확한 에러를 출력합니다 [[memory:3290478]] 