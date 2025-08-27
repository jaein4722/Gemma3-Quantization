#!/usr/bin/env python3
# unsloth_gemma_inference.py ────────────────────────────────────────────────────────────
import argparse, json, csv, pathlib, tqdm
import time
import psutil
from PIL import Image
from unsloth import FastVisionModel  # unsloth를 먼저 import
import torch, transformers
from transformers import (
    AutoTokenizer,
    logging as hf_logging,
)
from peft import PeftModel
from unicodedata import normalize
import os
import warnings

# 모든 경고 메시지 억제
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()  # HuggingFace transformers 로그 레벨을 error로 설정
os.environ["TRANSFORMERS_VERBOSITY"] = "error"  # 환경변수로도 설정
torch.set_float32_matmul_precision('high')  # TensorFloat32 경고 제거

def get_available_gpu_indices():
    """실제 사용 가능한 GPU 인덱스 목록 반환 (CUDA_VISIBLE_DEVICES 고려)"""
    import os
    
    if not torch.cuda.is_available():
        return [], []
    
    # CUDA_VISIBLE_DEVICES가 설정되어 있는 경우 해당 GPU들만 사용
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if visible_devices is not None:
        try:
            # CUDA_VISIBLE_DEVICES에 지정된 실제 GPU 인덱스들
            actual_gpu_indices = [int(idx) for idx in visible_devices.split(',') if idx.strip()]
            # PyTorch가 인식하는 가상 인덱스 (0, 1, 2, ...)와 매핑
            available_indices = list(range(len(actual_gpu_indices)))
            return available_indices, actual_gpu_indices
        except ValueError:
            # CUDA_VISIBLE_DEVICES 파싱 실패시 기본 방식 사용
            pass
    
    # CUDA_VISIBLE_DEVICES가 없거나 파싱 실패시 모든 GPU 사용
    device_count = torch.cuda.device_count()
    indices = list(range(device_count))
    return indices, indices  # 가상 인덱스와 실제 인덱스가 동일

def get_nvidia_smi_memory():
    """nvidia-smi와 동일한 GPU 메모리 정보 반환"""
    try:
        import pynvml
        pynvml.nvmlInit()
        
        virtual_indices, actual_indices = get_available_gpu_indices()
        nvidia_memory = {}
        
        for virtual_idx, actual_idx in zip(virtual_indices, actual_indices):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(actual_idx)
                memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                # GPU 이름 가져오기 (버전 호환성 처리)
                gpu_name_raw = pynvml.nvmlDeviceGetName(handle)
                if isinstance(gpu_name_raw, bytes):
                    gpu_name = gpu_name_raw.decode('utf-8')
                else:
                    gpu_name = str(gpu_name_raw)
                
                nvidia_memory[f"GPU_{actual_idx}"] = {
                    "virtual_index": virtual_idx,
                    "actual_index": actual_idx,
                    "name": gpu_name,
                    "used_mb": memory_info.used / 1024 / 1024,
                    "total_mb": memory_info.total / 1024 / 1024,
                    "free_mb": memory_info.free / 1024 / 1024,
                    "usage_percent": (memory_info.used / memory_info.total * 100) if memory_info.total > 0 else 0
                }
            except Exception as e:
                print(f"⚠️ GPU {actual_idx} 정보 가져오기 실패: {e}")
                continue
                
        return nvidia_memory
        
    except ImportError:
        print("⚠️ pynvml이 설치되지 않음. pip install pynvml로 설치하면 정확한 VRAM 측정 가능")
        return {}
    except Exception as e:
        print(f"⚠️ nvidia-smi 정보 가져오기 실패: {e}")
        return {}

def get_gpu_memory_mb():
    """Multi-GPU 환경에서 실제 사용 가능한 모든 GPU의 메모리 사용량을 MB 단위로 반환 (nvidia-smi 기준)"""
    nvidia_memory = get_nvidia_smi_memory()
    if nvidia_memory:
        return sum(gpu_info["used_mb"] for gpu_info in nvidia_memory.values())
    
    # pynvml 사용 불가능한 경우 PyTorch 메모리 사용
    if not torch.cuda.is_available():
        return 0
    
    virtual_indices, actual_indices = get_available_gpu_indices()
    total_memory = 0
    
    for virtual_idx in virtual_indices:
        with torch.cuda.device(virtual_idx):
            total_memory += torch.cuda.memory_allocated() / 1024 / 1024
    
    return total_memory

def get_gpu_memory_per_device():
    """각 GPU별 메모리 사용량을 딕셔너리로 반환 (nvidia-smi + PyTorch 정보)"""
    if not torch.cuda.is_available():
        return {}
    
    # nvidia-smi 정보 우선 사용
    nvidia_memory = get_nvidia_smi_memory()
    
    virtual_indices, actual_indices = get_available_gpu_indices()
    memory_per_gpu = {}
    
    for virtual_idx, actual_idx in zip(virtual_indices, actual_indices):
        with torch.cuda.device(virtual_idx):
            # PyTorch 메모리 정보
            torch_allocated = torch.cuda.memory_allocated() / 1024 / 1024
            torch_reserved = torch.cuda.memory_reserved() / 1024 / 1024
            total = torch.cuda.get_device_properties(virtual_idx).total_memory / 1024 / 1024
            gpu_name = torch.cuda.get_device_name(virtual_idx)
            
            # nvidia-smi 정보가 있으면 우선 사용
            nvidia_info = nvidia_memory.get(f"GPU_{actual_idx}")
            if nvidia_info:
                memory_per_gpu[f"GPU_{actual_idx}"] = {
                    "virtual_index": virtual_idx,
                    "actual_index": actual_idx,
                    "name": nvidia_info["name"],
                    "nvidia_used_mb": nvidia_info["used_mb"],  # nvidia-smi 기준
                    "nvidia_total_mb": nvidia_info["total_mb"],
                    "nvidia_usage_percent": nvidia_info["usage_percent"],
                    "torch_allocated_mb": torch_allocated,  # PyTorch 할당
                    "torch_reserved_mb": torch_reserved,    # PyTorch 예약
                    "torch_total_mb": total,
                }
            else:
                # nvidia-smi 정보가 없으면 PyTorch 정보만 사용
                memory_per_gpu[f"GPU_{actual_idx}"] = {
                    "virtual_index": virtual_idx,
                    "actual_index": actual_idx,
                    "name": gpu_name,
                    "allocated_mb": torch_allocated,
                    "reserved_mb": torch_reserved,
                    "total_mb": total,
                    "usage_percent": (torch_allocated / total * 100) if total > 0 else 0
                }
    
    return memory_per_gpu

def print_model_device_map(model):
    """모델의 디바이스 분산 상태를 출력 (실제 GPU 번호 포함)"""
    virtual_indices, actual_indices = get_available_gpu_indices()
    gpu_mapping = {f"cuda:{v}": f"cuda:{a}" for v, a in zip(virtual_indices, actual_indices)}
    
    if hasattr(model, 'hf_device_map'):
        print("▣ 모델 분산 상태:")
        for module_name, device in model.hf_device_map.items():
            actual_device = gpu_mapping.get(str(device), str(device))
            if str(device) != actual_device:
                print(f"   • {module_name}: {device} (실제 {actual_device})")
            else:
                print(f"   • {module_name}: {device}")
    else:
        print("▣ 단일 GPU 모드 또는 분산 정보 없음")

def get_process_memory_mb():
    """현재 프로세스의 메모리 사용량을 MB 단위로 반환"""
    return psutil.Process().memory_info().rss / 1024 / 1024

def collect_images(root):
    exts = {".jpg",".jpeg",".png",".bmp",".gif",".tif",".tiff"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)

def plate_from_name(fn:str):
    return pathlib.Path(fn).stem.split("_")[-1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q","--question",required=True,
                    help="{번호} 자리 치환용 질문 템플릿")
    ap.add_argument("--data_path",default="..")
    ap.add_argument("--img_dir", default="images")
    ap.add_argument("--out_dir", default="../outputs/unsloth")
    ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--quant",choices=["8bit","4bit","fp16"],default="4bit")
    # 다중 GPU 옵션
    ap.add_argument("--multi_gpu", action="store_true", help="다중 GPU 사용")
    ap.add_argument("--max_memory_per_gpu", default="40GiB", help="GPU당 최대 메모리")
    ap.add_argument("--lora_model", default=None, help="LoRA 어댑터 모델 경로")
    ap.add_argument("--model_id", default="google/gemma-3-12b-it", 
                    help="사용할 모델 ID (예: google/gemma-3-4b-it, google/gemma-3-12b-it)")
    args = ap.parse_args()

    root   = pathlib.Path(args.data_path).expanduser().resolve()
    imgdir = (root/args.img_dir).resolve()
    outdir = (root/args.out_dir).resolve(); outdir.mkdir(parents=True,exist_ok=True)
    out_json, out_csv = outdir/"results.json", outdir/"results.csv"

    # 전체 시작 시간 기록
    total_start_time = time.time()
    
    print(f"▣ Unsloth 모델 로드 중… ({args.quant})")
    model_load_start = time.time()
    
    # Multi-GPU 지원 상태 확인
    import os
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    virtual_indices, actual_indices = get_available_gpu_indices()
    
    if args.multi_gpu and len(actual_indices) > 1:
        first_actual_gpu = actual_indices[0] if actual_indices else 0
        print(f"⚠️  Unsloth는 현재 단일 GPU만 지원합니다.")
        print(f"   📌 {len(actual_indices)}개 GPU 중 GPU {first_actual_gpu} (첫 번째 가시 GPU)만 사용됩니다.")
        print("   📌 Multi-GPU가 필요한 경우 일반 inference.py 또는 vLLM 버전을 사용하세요.")
    elif args.multi_gpu and len(actual_indices) == 1:
        first_actual_gpu = actual_indices[0] if actual_indices else 0
        print(f"▣ Multi-GPU 옵션이 설정되었지만 GPU {first_actual_gpu} 1개만 감지되었습니다.")
    
    # GPU 환경 정보 출력
    if visible_devices:
        print(f"▣ CUDA_VISIBLE_DEVICES: {visible_devices}")
    else:
        print("▣ CUDA_VISIBLE_DEVICES: 설정되지 않음 (모든 GPU 사용)")
    
    # Unsloth FastVisionModel로 모델 로드
    if args.quant == "4bit":
        load_in_4bit = True
    else:
        load_in_4bit = False
    
    model, processor = FastVisionModel.from_pretrained(
        model_name=args.model_id,
        load_in_4bit=load_in_4bit,
        use_gradient_checkpointing=False,  # 추론시에는 비활성화
    )
    
    # LoRA 어댑터 로딩 (옵션)
    if args.lora_model:
        print(f"▣ LoRA 어댑터 로드 중: {args.lora_model}")
        model = PeftModel.from_pretrained(model, args.lora_model)
        model.eval()
        lora_tokenizer = AutoTokenizer.from_pretrained(args.lora_model)
        processor.tokenizer = lora_tokenizer
        if processor.tokenizer.chat_template is not None:
            processor.chat_template = processor.tokenizer.chat_template
        print(f"▣ LoRA 어댑터 적용 완료")
    
    # Unsloth 추론 모드 활성화
    FastVisionModel.for_inference(model)
    
    model_load_time = time.time() - model_load_start
    print(f"▣ 모델 로드 완료 ({model_load_time:.2f}초)")
    
    # Multi-GPU 상태 확인 및 출력 (Unsloth는 단일 GPU만 사용)
    print_model_device_map(model)
    
    # 모델 로드 후 메모리 사용량
    initial_gpu_memory = get_gpu_memory_mb()
    initial_process_memory = get_process_memory_mb()
    gpu_memory_per_device = get_gpu_memory_per_device()
    
    print(f"▣ 초기 GPU 메모리: {initial_gpu_memory:.1f}MB (전체), 프로세스 메모리: {initial_process_memory:.1f}MB")
    
    # GPU별 메모리 상세 정보
    if len(gpu_memory_per_device) > 1:
        first_actual_gpu = actual_indices[0] if actual_indices else 0
        print(f"▣ GPU별 메모리 사용량 (Unsloth는 GPU {first_actual_gpu}만 사용):")
        for gpu_key, memory_info in gpu_memory_per_device.items():
            actual_idx = memory_info['actual_index']
            virtual_idx = memory_info['virtual_index']
            gpu_name = memory_info['name']
            
            status = " ✅ 사용중" if virtual_idx == 0 else " ⭕ 미사용"
            
            # nvidia-smi 정보가 있는 경우
            if 'nvidia_used_mb' in memory_info:
                nvidia_used = memory_info['nvidia_used_mb']
                nvidia_total = memory_info['nvidia_total_mb']
                nvidia_usage = memory_info['nvidia_usage_percent']
                torch_allocated = memory_info['torch_allocated_mb']
                torch_reserved = memory_info['torch_reserved_mb']
                
                if actual_idx != virtual_idx:
                    print(f"   • GPU {actual_idx} (가상 {virtual_idx}): {nvidia_used:.1f}MB / {nvidia_total:.1f}MB ({nvidia_usage:.1f}%) - {gpu_name}{status}")
                else:
                    print(f"   • GPU {actual_idx}: {nvidia_used:.1f}MB / {nvidia_total:.1f}MB ({nvidia_usage:.1f}%) - {gpu_name}{status}")
                
                if virtual_idx == 0 and (torch_allocated > 0 or torch_reserved > 0):
                    print(f"     └─ PyTorch: {torch_allocated:.1f}MB 할당, {torch_reserved:.1f}MB 예약")
            else:
                # PyTorch 정보만 있는 경우
                allocated = memory_info['allocated_mb']
                reserved = memory_info.get('reserved_mb', 0)
                total = memory_info['total_mb']
                usage = memory_info['usage_percent']
                
                if actual_idx != virtual_idx:
                    print(f"   • GPU {actual_idx} (가상 {virtual_idx}): {allocated:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name} [PyTorch만]{status}")
                else:
                    print(f"   • GPU {actual_idx}: {allocated:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name} [PyTorch만]{status}")
                
                if virtual_idx == 0 and reserved > 0:
                    print(f"     └─ PyTorch 예약: {reserved:.1f}MB")
                    
    elif len(gpu_memory_per_device) == 1:
        gpu_key, memory_info = next(iter(gpu_memory_per_device.items()))
        actual_idx = memory_info['actual_index']
        virtual_idx = memory_info['virtual_index']
        gpu_name = memory_info['name']
        
        # nvidia-smi 정보가 있는 경우
        if 'nvidia_used_mb' in memory_info:
            nvidia_used = memory_info['nvidia_used_mb']
            nvidia_total = memory_info['nvidia_total_mb']
            nvidia_usage = memory_info['nvidia_usage_percent']
            torch_allocated = memory_info['torch_allocated_mb']
            torch_reserved = memory_info['torch_reserved_mb']
            
            if actual_idx != virtual_idx:
                print(f"▣ GPU {actual_idx} (가상 {virtual_idx}): {nvidia_used:.1f}MB / {nvidia_total:.1f}MB ({nvidia_usage:.1f}%) - {gpu_name}")
            else:
                print(f"▣ GPU {actual_idx}: {nvidia_used:.1f}MB / {nvidia_total:.1f}MB ({nvidia_usage:.1f}%) - {gpu_name}")
                
            if torch_allocated > 0 or torch_reserved > 0:
                print(f"   └─ PyTorch: {torch_allocated:.1f}MB 할당, {torch_reserved:.1f}MB 예약")
        else:
            # PyTorch 정보만 있는 경우
            allocated = memory_info['allocated_mb']
            reserved = memory_info.get('reserved_mb', 0)
            total = memory_info['total_mb']
            usage = memory_info['usage_percent']
            
            if actual_idx != virtual_idx:
                print(f"▣ GPU {actual_idx} (가상 {virtual_idx}): {allocated:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name} [PyTorch만]")
            else:
                print(f"▣ GPU {actual_idx}: {allocated:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name} [PyTorch만]")
                
            if reserved > 0:
                print(f"   └─ PyTorch 예약: {reserved:.1f}MB")
    
    imgs = collect_images(imgdir)
    if not imgs:
        raise RuntimeError(f"이미지 없음: {imgdir}")
    print(f"▣ {len(imgs)}개 이미지 발견")

    results = []
    total_inference_time = 0
    
    # ───────────────── CSV를 미리 열어두고 실시간 기록 ────────────────
    with out_csv.open("w", newline="", encoding="utf-8") as f_csv:
        wr = csv.writer(f_csv)
        wr.writerow(["image", "answer", "inference_time_sec", "gpu_memory_mb", "process_memory_mb"])  # 헤더 수정

        for i in tqdm.trange(0, len(imgs), args.batch, desc="번호판 추론"):
            batch_paths = imgs[i:i+args.batch]
            
            # 배치 처리
            for path in batch_paths:
                # 추론 시작 시간 및 메모리
                inference_start_time = time.time()
                pre_inference_gpu_mem = get_gpu_memory_mb()
                pre_inference_process_mem = get_process_memory_mb()
                
                img = Image.open(path).convert("RGB")
                q = args.question.replace("{번호}", plate_from_name(path.name))
                
                # 공식 예제에 따른 메시지 구조
                messages = [
                    {
                        "role": "system", 
                        "content": [
                            {"type": "text", "text": "You are an expert OCR assistant that can read and interpret text from images accurately."},
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": q},
                        ],
                    },
                ]

                # Unsloth 추론 처리
                input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = processor(
                    img,
                    input_text,
                    add_special_tokens=False,
                    return_tensors="pt"
                ).to(model.device)

                input_len = inputs["input_ids"].shape[-1]

                with torch.inference_mode():
                    generation = model.generate(
                        **inputs,
                        max_new_tokens=100,
                        do_sample=False
                    )
                    generation = generation[0][input_len:]

                decoded = processor.tokenizer.decode(generation, skip_special_tokens=True)
                
                # 추론 완료 시간 및 메모리
                inference_time = time.time() - inference_start_time
                post_inference_gpu_mem = get_gpu_memory_mb()
                post_inference_process_mem = get_process_memory_mb()
                
                total_inference_time += inference_time
                
                # 결과 후처리
                ans = normalize("NFKC", decoded).replace("\u200b", "").strip()

                # 메모리 사용량은 추론 후 최대값으로 기록
                max_gpu_mem = max(pre_inference_gpu_mem, post_inference_gpu_mem)
                max_process_mem = max(pre_inference_process_mem, post_inference_process_mem)

                wr.writerow([path.name, ans, f"{inference_time:.3f}", f"{max_gpu_mem:.1f}", f"{max_process_mem:.1f}"])   # ▼ CSV 실시간 기록
                f_csv.flush()                   #   └─ 즉시 디스크 반영

                results.append({
                    "image": path.name, 
                    "answer": ans,
                    "inference_time_sec": round(inference_time, 3),
                    "gpu_memory_mb": round(max_gpu_mem, 1),
                    "process_memory_mb": round(max_process_mem, 1)
                })

    total_time = time.time() - total_start_time
    avg_inference_time = total_inference_time / len(results) if results else 0
    
    # 성능 요약 정보 추가
    performance_summary = {
        "total_images": len(results),
        "total_time_sec": round(total_time, 2),
        "model_load_time_sec": round(model_load_time, 2),
        "total_inference_time_sec": round(total_inference_time, 2),
        "avg_inference_time_sec": round(avg_inference_time, 3),
        "initial_gpu_memory_mb": round(initial_gpu_memory, 1),
        "initial_process_memory_mb": round(initial_process_memory, 1),
        "gpu_memory_per_device": gpu_memory_per_device, # GPU별 메모리 정보 추가
        "model_id": args.model_id,
        "quantization": args.quant,
        "lora_model": args.lora_model,
        "multi_gpu_requested": args.multi_gpu,
        "actual_gpu_count": torch.cuda.device_count(),
        "unsloth_multi_gpu_support": False  # Unsloth 제약사항 명시
    }
    
    # ───────────────── JSON 저장 (성능 정보 포함) ────────────────
    final_results = {
        "performance_summary": performance_summary,
        "results": results
    }
    out_json.write_text(json.dumps(final_results, ensure_ascii=False, indent=2))
    
    # 성능 요약 출력
    print(f"\n✓ 완료: {len(results)}개 결과를 {outdir} 에 저장했습니다.")
    print(f"📊 성능 요약:")
    print(f"   • 전체 시간: {total_time:.2f}초")
    print(f"   • 모델 로드: {model_load_time:.2f}초")
    print(f"   • 추론 시간: {total_inference_time:.2f}초 (평균: {avg_inference_time:.3f}초/이미지)")
    print(f"   • GPU 메모리: {initial_gpu_memory:.1f}MB (전체)")
    print(f"   • 처리량: {len(results)/total_inference_time:.2f} images/sec")
    
    # Multi-GPU 상태 요약
    if torch.cuda.device_count() > 1:
        print(f"   • GPU 개수: {torch.cuda.device_count()}개 (Unsloth는 GPU 0만 사용)")
    else:
        print(f"   • GPU 개수: {torch.cuda.device_count()}개")

if __name__ == "__main__":
    main() 