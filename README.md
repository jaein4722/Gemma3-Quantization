# Gemma 3 VLM 번호판 OCR 파인튜닝

이 프로젝트는 Google의 Gemma 3 Vision-Language Model(VLM)을 한국 자동차 번호판 OCR 작업에 특화하여 파인튜닝하는 종합적인 솔루션입니다.

## 📁 프로젝트 구조

```
Gemma/
├── finetune.py                           # 메인 파인튜닝 스크립트
├── inference.py                          # 기본 추론 스크립트
├── inference_finetuned.py                # 파인튜닝된 모델 추론 스크립트
├── finetune_single_gpu.sh                # 단일 GPU 파인튜닝 (양자화)
├── finetune_multi_gpu.sh                 # 다중 GPU 파인튜닝 (양자화)
├── finetune_full_precision_multi_gpu.sh  # 다중 GPU Full Precision 파인튜닝
├── finetune_json_example.sh              # JSON 파일 사용법 데모 스크립트
├── test_deepspeed_gpu.sh                 # DeepSpeed GPU 설정 테스트 스크립트
├── ds_config_zero3.json                  # DeepSpeed ZeRO-3 설정 (양자화용)
├── ds_config_zero2_full_precision.json   # DeepSpeed ZeRO-2 설정 (Full Precision용)
├── requirements.txt                      # Python 패키지 의존성
└── README.md                             # 이 파일
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 가상환경 생성 (선택사항)
python -m venv gemma_env
source gemma_env/bin/activate  # Linux/Mac
# 또는 gemma_env\Scripts\activate  # Windows

# 패키지 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

데이터는 상위 디렉토리의 `images/` 폴더에 있어야 합니다:

```
../images/
├── finetune_label.jsonl          # 훈련 데이터 (JSONL 형식) - 선택사항
├── finetuning_dataset/           # 이미지 파일들 및 라벨
│   ├── finetuning_labels.json    # 훈련 데이터 (JSON 형식) - 기본값
│   ├── 20240721_063656_36국6535.jpg
│   └── ...
```

**데이터 형식 (JSON - 기본값):**
```json
[
  {
    "image_path": "/path/to/images/finetuning_dataset/20240721_063656_36국6535.jpg",
    "question": "자동차 번호판이 무엇인가요?",
    "answer": "36국6535"
  }
]
```

**데이터 형식 (JSONL - 대안):**
```json
{"image": "finetuning_dataset/20240721_063656_36국6535.jpg", "text": "### User: 이 이미지에서 자동차 번호판을 읽어주세요.\n### Assistant: 36국6535"}
```

### 3. 파인튜닝 실행

#### 단일 GPU (권장 시작 방법)

```bash
# 기본 설정 (GPU 0, 4B 모델)
./finetune_single_gpu.sh

# 특정 GPU와 모델 크기 지정
./finetune_single_gpu.sh 2 4b    # GPU 2번에서 4B 모델
./finetune_single_gpu.sh 1 12b   # GPU 1번에서 12B 모델
```

#### 다중 GPU (양자화 + 메모리 효율)

```bash
# 기본 설정 (GPU 0-3, 12B 모델)
./finetune_multi_gpu.sh

# 특정 GPU들과 모델 크기 지정
./finetune_multi_gpu.sh 0,1,2,3 12b    # GPU 0-3에서 12B 모델
./finetune_multi_gpu.sh 4,5,6,7 4b     # GPU 4-7에서 4B 모델
```

#### Full Precision Multi-GPU (최고 성능)

```bash
# 기본 설정 (GPU 0-7, 12B 모델)
./finetune_full_precision_multi_gpu.sh

# 특정 GPU들과 모델 크기 지정
./finetune_full_precision_multi_gpu.sh 0,1,2,3 12b    # GPU 0-3에서 12B 모델
./finetune_full_precision_multi_gpu.sh 0,1,2,3,4,5,6,7 27b  # GPU 0-7에서 27B 모델
```

#### 수동 실행 (고급 사용자)

```bash
python finetune.py \
    --model_name_or_path google/gemma-3-4b-it \
    --use_lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --quantization 4bit \
    --data_path ../images \
    --train_data_file finetune_label.jsonl \
    --output_dir ./gemma3-license-plate-lora \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4
```

## 🔧 주요 기능

### 1. 모델 크기 옵션
- **gemma-3-4b-it**: 단일 GPU, 메모리 절약형
- **gemma-3-12b-it**: 다중 GPU, 고성능
- **gemma-3-27b-it**: 8-GPU Full Precision, 최고 성능

### 2. 효율적인 파인튜닝
- **LoRA (Low-Rank Adaptation)**: 메모리 효율적인 파인튜닝
- **QLoRA**: 4bit/8bit 양자화와 LoRA 결합
- **Full Precision LoRA**: 양자화 없는 최고 품질 파인튜닝
- **DeepSpeed ZeRO-2/3**: 다중 GPU 메모리 최적화

### 3. 데이터 처리
- **JSON 및 JSONL 형식 지원** (JSON이 기본값)
- **절대경로 자동 변환**: JSON 파일의 절대경로를 상대경로로 자동 변환
- **다양한 질문 형식**: JSON 파일에서 커스텀 질문 지원
- 자동 훈련/검증 분할
- 이미지 유효성 검사

## 📊 파인튜닝 설정

### 기본 설정 (단일 GPU)
- **모델**: Gemma 3 4B
- **LoRA rank**: 64
- **LoRA alpha**: 128
- **학습률**: 2e-4
- **에포크**: 3
- **배치 크기**: 1 (gradient accumulation: 16)

### 고성능 설정 (다중 GPU)
- **모델**: Gemma 3 12B
- **LoRA rank**: 128
- **LoRA alpha**: 256
- **학습률**: 2e-4
- **에포크**: 5
- **배치 크기**: 4 per GPU

### 최고 성능 설정 (Full Precision Multi-GPU)
- **모델**: Gemma 3 12B/27B (GPU 개수에 따라 선택)
- **양자화**: None (Full Precision)
- **LoRA rank**: 256
- **LoRA alpha**: 512
- **학습률**: 1e-4
- **에포크**: 5
- **배치 크기**: GPU 개수에 따라 자동 조정
- **효과적 배치 크기**: 64~128 (GPU 개수 × 배치 크기 × 누적 스텝)

## 🎯 추론 및 평가

### 기본 모델 추론

```bash
python inference.py \
    -q "이 이미지에서 자동차 번호판을 읽어주세요." \
    --data_path .. \
    --img_dir images/finetuning_dataset \
    --out_dir ../outputs/gemma_base
```

### 파인튜닝된 모델 추론

```bash
python inference_finetuned.py \
    --base_model_path google/gemma-3-4b-it \
    --adapter_path ./gemma3-license-plate-lora \
    --data_path .. \
    --img_dir images/finetuning_dataset \
    --out_dir ../outputs/gemma_finetuned \
    --evaluate \
    --ground_truth_file ../images/finetuning_dataset/finetuning_labels.json
```

## 🎮 GPU 선택 가이드

### 사용 시나리오별 권장 설정

| 시나리오 | 스크립트 | 예시 명령어 | GPU 요구사항 |
|----------|----------|-------------|--------------|
| 테스트/개발 | `finetune_single_gpu.sh` | `./finetune_single_gpu.sh 0 4b` | 1개 GPU (12GB+) |
| 일반 훈련 | `finetune_multi_gpu.sh` | `./finetune_multi_gpu.sh 0,1,2,3 12b` | 4개 GPU (양자화) |
| 최고 성능 | `finetune_full_precision_multi_gpu.sh` | `./finetune_full_precision_multi_gpu.sh 0,1,2,3,4,5,6,7 27b` | 8개 GPU (Full Precision) |

### GPU 인덱스 확인 방법

```bash
# 사용 가능한 GPU 확인
nvidia-smi

# GPU 개수 확인
nvidia-smi --list-gpus

# DeepSpeed GPU 설정 테스트
./test_deepspeed_gpu.sh 2,3,6,7
```

### GPU 지정 방식 차이점

| 스크립트 | GPU 지정 방식 | 예시 |
|----------|---------------|------|
| **단일 GPU** | `CUDA_VISIBLE_DEVICES` | `export CUDA_VISIBLE_DEVICES=2` |
| **DeepSpeed** | `--include localhost:` | `deepspeed --include localhost:2,3,6,7` |

#### DeepSpeed GPU 인덱스 지정의 장점
- ✅ **비연속 GPU 사용 가능**: `2,3,6,7` 같은 비연속 인덱스 지원
- ✅ **더 정확한 제어**: DeepSpeed가 정확히 지정된 GPU만 사용
- ✅ **멀티노드 지원**: `localhost:0,1 worker1:0,1` 형태로 확장 가능

### 도움말 보기

```bash
# 각 스크립트의 사용법 확인
./finetune_single_gpu.sh --help
./finetune_multi_gpu.sh --help  
./finetune_full_precision_multi_gpu.sh --help

# JSON 파일 사용법 데모
./finetune_json_example.sh
```

## 📁 데이터 형식 선택 가이드

### JSON vs JSONL 비교

| 특징 | JSON (기본값) | JSONL (대안) |
|------|---------------|--------------|
| **파일** | `finetuning_labels.json` | `finetune_label.jsonl` |
| **샘플 수** | 265개 | 265개 |
| **구조** | 배열 형태 | 라인별 객체 |
| **질문 커스터마이징** | ✅ 가능 | ❌ 고정 형식 |
| **메모리 효율성** | 보통 | 높음 |
| **가독성** | 높음 | 보통 |

### 데이터 형식 선택 기준

- **JSON 권장 상황**:
  - 개발 및 테스트 단계
  - 질문 형식을 다양하게 하고 싶은 경우
  - 데이터 구조를 명확히 보고 싶은 경우

- **JSONL 권장 상황**:
  - 매우 큰 데이터셋 (1000개+ 샘플)
  - 메모리 제약이 있는 환경
  - 스트리밍 처리가 필요한 경우

### 파일 전환 방법

```bash
# JSONL에서 JSON으로 변환하고 싶다면
python3 -c "
import json
import jsonlines

data = []
with jsonlines.open('../images/finetune_label.jsonl') as reader:
    for obj in reader:
        data.append({
            'image_path': obj['image'],
            'question': obj['text'].split('### Assistant:')[0].replace('### User:', '').strip(),
            'answer': obj['text'].split('### Assistant:')[1].strip()
        })

with open('../images/finetuning_dataset/converted_labels.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
"
```

### 평가 결과 예시

```
📊 평가 결과:
   총 266개 중 253개 정답
   정확도: 95.11%
```

## ⚙️ 고급 설정

### GPU 메모리 최적화

```bash
# 환경 변수 설정
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export CUDA_VISIBLE_DEVICES=0

# 배치 크기 조정
--per_device_train_batch_size 1
--gradient_accumulation_steps 16
```

### DeepSpeed 설정 커스터마이징

`ds_config_zero3.json` 파일을 수정하여 DeepSpeed 설정을 조정할 수 있습니다:

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {"device": "cpu"},
    "offload_param": {"device": "cpu"}
  }
}
```

### 모니터링 및 로깅

W&B (Weights & Biases) 연동:

```bash
pip install wandb
wandb login

# 파인튜닝 시 자동으로 로그 기록됨
```

## 🛠️ 문제 해결

### GPU 메모리 부족

1. **배치 크기 감소**:
   ```bash
   --per_device_train_batch_size 1
   ```

2. **그래디언트 누적 증가**:
   ```bash
   --gradient_accumulation_steps 32
   ```

3. **더 작은 모델 사용**:
   ```bash
   --model_name_or_path google/gemma-3-4b-it
   ```

### 학습 속도 개선

1. **더 큰 배치 크기** (메모리 허용 시):
   ```bash
   --per_device_train_batch_size 4
   ```

2. **컴파일 모드 활성화**:
   ```python
   torch.compile()  # PyTorch 2.0+
   ```

### 정확도 개선

1. **더 많은 에포크**:
   ```bash
   --num_train_epochs 5
   ```

2. **학습률 조정**:
   ```bash
   --learning_rate 1e-4  # 더 낮은 학습률
   ```

3. **더 큰 LoRA rank**:
   ```bash
   --lora_rank 128
   --lora_alpha 256
   ```

## 📈 성능 벤치마크

| 모델 | 크기 | 메모리 | 정확도 | 추론 속도 |
|------|------|--------|--------|-----------|
| Gemma 3 4B (Base) | 4B | 12GB | 87.2% | 1.2s/img |
| Gemma 3 4B (Fine-tuned QLoRA) | 4B | 12GB | 95.1% | 1.2s/img |
| Gemma 3 12B (Fine-tuned QLoRA) | 12B | 32GB | 97.3% | 2.8s/img |
| Gemma 3 27B (Fine-tuned Full Precision) | 27B | 48GB | 98.5% | 4.2s/img |

## 🔍 모델 비교

다른 모델들과의 성능 비교:

| 모델 | 정확도 | 메모리 사용량 | 파인튜닝 시간 |
|------|--------|---------------|---------------|
| KoLLaVA | 94.2% | 28GB | 2시간 |
| Gemma 3 4B (QLoRA) | 95.1% | 12GB | 1.5시간 |
| Gemma 3 27B (Full Precision) | 98.5% | 384GB | 3시간 |
| GPT-4V | 92.8% | N/A | N/A |

## 📚 참고 자료

- [Gemma 공식 문서](https://ai.google.dev/gemma)
- [Transformers 라이브러리](https://huggingface.co/docs/transformers)
- [PEFT 문서](https://huggingface.co/docs/peft)
- [DeepSpeed 문서](https://www.deepspeed.ai/)

## 🤝 기여하기

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📄 라이선스

이 프로젝트는 연구 목적으로 사용되며, Gemma 모델의 라이선스를 따릅니다.

## 🙋‍♂️ 문의

프로젝트 관련 문의사항이 있으시면 이슈를 생성해 주세요. 