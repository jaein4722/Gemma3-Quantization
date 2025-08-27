#!/usr/bin/env python3
# vllm_gemma_inference.py ───────────────────────────────────────────────────────
import argparse, json, csv, pathlib, tqdm
import time
import psutil
from PIL import Image
import torch
from vllm import LLM, SamplingParams
from unicodedata import normalize
import os
import warnings

# 모든 경고 메시지 억제
warnings.filterwarnings("ignore")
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
                print(f"❌ GPU {actual_idx} 정보 가져오기 실패: {e}")
                raise RuntimeError(f"GPU {actual_idx} 메모리 정보를 가져올 수 없습니다") from e
                
        return nvidia_memory
        
    except ImportError:
        print("❌ pynvml이 설치되지 않음. pip install pynvml로 설치 필요")
        raise RuntimeError("pynvml 라이브러리가 필요합니다")
    except Exception as e:
        print(f"❌ nvidia-smi 정보 가져오기 실패: {e}")
        raise RuntimeError("nvidia-smi 정보를 가져올 수 없습니다") from e

def get_gpu_memory_mb():
    """Multi-GPU 환경에서 실제 사용 가능한 모든 GPU의 메모리 사용량을 MB 단위로 반환 (nvidia-smi 기준)"""
    nvidia_memory = get_nvidia_smi_memory()
    return sum(gpu_info["used_mb"] for gpu_info in nvidia_memory.values())

def get_gpu_memory_per_device():
    """각 GPU별 메모리 사용량을 딕셔너리로 반환 (nvidia-smi + PyTorch 정보)"""
    if not torch.cuda.is_available():
        return {}
    
    # nvidia-smi 정보 사용
    nvidia_memory = get_nvidia_smi_memory()
    
    virtual_indices, actual_indices = get_available_gpu_indices()
    memory_per_gpu = {}
    
    for virtual_idx, actual_idx in zip(virtual_indices, actual_indices):
        # nvidia-smi 정보가 있으면 사용
        nvidia_info = nvidia_memory.get(f"GPU_{actual_idx}")
        if nvidia_info:
            memory_per_gpu[f"GPU_{actual_idx}"] = nvidia_info
    
    return memory_per_gpu

def print_vllm_gpu_info(tensor_parallel_size):
    """vLLM GPU 분산 상태를 출력"""
    virtual_indices, actual_indices = get_available_gpu_indices()
    
    print("▣ vLLM 분산 상태:")
    if tensor_parallel_size > 1:
        used_gpus = actual_indices[:tensor_parallel_size] if len(actual_indices) >= tensor_parallel_size else actual_indices
        print(f"   • 텐서 병렬 크기: {tensor_parallel_size}")
        print(f"   • 사용 GPU: {used_gpus}")
        for i, gpu_idx in enumerate(used_gpus):
            print(f"   • Rank {i}: GPU {gpu_idx}")
    else:
        first_gpu = actual_indices[0] if actual_indices else 0
        print(f"   • 단일 GPU 모드: GPU {first_gpu}")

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
    ap.add_argument("--out_dir", default="../outputs/vllm")
    ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--quant",choices=["none","awq","gptq","fp16","bf16"],default="fp16")
    # vLLM 관련 옵션
    ap.add_argument("--tensor_parallel_size", type=int, default=1, help="텐서 병렬 크기 (다중 GPU)")
    ap.add_argument("--max_model_len", type=int, default=4096, help="최대 모델 길이")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90, help="GPU 메모리 사용률")
    ap.add_argument("--max_new_tokens", type=int, default=100, help="최대 새 토큰 수")
    ap.add_argument("--temperature", type=float, default=0.0, help="샘플링 온도")
    ap.add_argument("--top_p", type=float, default=1.0, help="Top-p 샘플링")
    # vLLM 0.4+ : top_k < 0  → 비활성화
    ap.add_argument("--top_k", type=int, default=-1, help="Top-k 샘플링 (음수면 비활성)")
    ap.add_argument("--model_id", default="google/gemma-3-12b-it", 
                    help="사용할 모델 ID (예: google/gemma-3-4b-it, google/gemma-3-12b-it)")
    args = ap.parse_args()

    root   = pathlib.Path(args.data_path).expanduser().resolve()
    imgdir = (root/args.img_dir).resolve()
    outdir = (root/args.out_dir).resolve(); outdir.mkdir(parents=True,exist_ok=True)
    out_json, out_csv = outdir/"results.json", outdir/"results.csv"

    # 전체 시작 시간 기록
    total_start_time = time.time()
    
    print(f"▣ vLLM 모델 로드 중… ({args.quant})")
    model_load_start = time.time()
    
    # vLLM 모델 로딩 설정
    llm_kwargs = {
        "model": args.model_id,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tensor_parallel_size": args.tensor_parallel_size,
        "enforce_eager": True,  # CUDA graph 비활성화 (vision model 안정성)
    }
    
    # 양자화 설정
    if args.quant == "awq":
        llm_kwargs["quantization"] = "awq"
    elif args.quant == "gptq":
        llm_kwargs["quantization"] = "gptq"
    elif args.quant == "fp16":
        # vLLM은 "float16" | torch.float16 모두 허용
        llm_kwargs["dtype"] = "float16"
    elif args.quant == "bf16":
        llm_kwargs["dtype"] = torch.bfloat16
    # "none"인 경우 기본값 사용 (별도 설정 불필요)
    
    # vLLM 모델 초기화 (fallback 없이 실패시 종료)
    llm = LLM(**llm_kwargs)
    print(f"▣ vLLM 로딩 완료 (GPU: {args.tensor_parallel_size}개)")
    
    model_load_time = time.time() - model_load_start
    print(f"▣ 모델 로드 완료 ({model_load_time:.2f}초)")
    
    # vLLM GPU 상태 확인 및 출력
    print_vllm_gpu_info(args.tensor_parallel_size)
    
    # GPU 환경 정보 출력
    import os
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if visible_devices:
        print(f"▣ CUDA_VISIBLE_DEVICES: {visible_devices}")
    else:
        print("▣ CUDA_VISIBLE_DEVICES: 설정되지 않음 (모든 GPU 사용)")
    
    # 모델 로드 후 메모리 사용량
    initial_gpu_memory = get_gpu_memory_mb()
    initial_process_memory = get_process_memory_mb()
    gpu_memory_per_device = get_gpu_memory_per_device()
    
    print(f"▣ 초기 GPU 메모리: {initial_gpu_memory:.1f}MB (전체), 프로세스 메모리: {initial_process_memory:.1f}MB")
    
    # GPU별 메모리 상세 정보
    if len(gpu_memory_per_device) > 1:
        print("▣ GPU별 메모리 사용량:")
        for gpu_key, memory_info in gpu_memory_per_device.items():
            actual_idx = memory_info['actual_index']
            virtual_idx = memory_info['virtual_index']
            gpu_name = memory_info['name']
            used = memory_info['used_mb']
            total = memory_info['total_mb']
            usage = memory_info['usage_percent']
            
            if actual_idx != virtual_idx:
                print(f"   • GPU {actual_idx} (가상 {virtual_idx}): {used:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name}")
            else:
                print(f"   • GPU {actual_idx}: {used:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name}")
                
    elif len(gpu_memory_per_device) == 1:
        gpu_key, memory_info = next(iter(gpu_memory_per_device.items()))
        actual_idx = memory_info['actual_index']
        virtual_idx = memory_info['virtual_index']
        gpu_name = memory_info['name']
        used = memory_info['used_mb']
        total = memory_info['total_mb']
        usage = memory_info['usage_percent']
        
        if actual_idx != virtual_idx:
            print(f"▣ GPU {actual_idx} (가상 {virtual_idx}): {used:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name}")
        else:
            print(f"▣ GPU {actual_idx}: {used:.1f}MB / {total:.1f}MB ({usage:.1f}%) - {gpu_name}")
    
    # vLLM 샘플링 파라미터 설정
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k if args.top_k and args.top_k > 0 else -1,
    )
    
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

        for i in tqdm.trange(0, len(imgs), args.batch, desc="번호판 추론 (vLLM)"):
            batch_paths = imgs[i:i+args.batch]
            batch_inputs = []
            
            # 추론 시작 시간 및 메모리
            inference_start_time = time.time()
            pre_inference_gpu_mem = get_gpu_memory_mb()
            pre_inference_process_mem = get_process_memory_mb()
            
            # 배치 입력 구성 (vLLM의 generate API 사용)
            for path in batch_paths:
                # FD 누수 방지를 위해 context manager 사용
                with Image.open(path) as im:
                    img = im.convert("RGB")
                q = args.question.replace("{번호}", plate_from_name(path.name))
                
                # vLLM chat template을 위한 메시지 구조
                messages = [
                    {
                        "role": "system", 
                        "content": "You are an expert OCR assistant that can read and interpret text from images accurately."
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},  # 이미지는 multi_modal_data로 별도 전달
                            {"type": "text", "text": q},
                        ],
                    },
                ]
                
                # vLLM chat template 적용 (버전 호환)
                tok = llm.get_tokenizer()
                if getattr(tok, "chat_template", None):
                    prompt = tok.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    # chat template이 없으면 VLM으로서 문제가 있음
                    raise RuntimeError("VLM 모델에 chat template이 없습니다. 올바른 VLM 모델을 사용하세요.")
                
                # vLLM 입력 형식
                batch_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {"image": img},
                })
            
            # vLLM 배치 추론 실행 (fallback 없이 실패시 종료)
            outputs = llm.generate(batch_inputs, sampling_params)
            
            # 추론 완료 시간 및 메모리
            inference_time = time.time() - inference_start_time
            post_inference_gpu_mem = get_gpu_memory_mb()
            post_inference_process_mem = get_process_memory_mb()
            
            total_inference_time += inference_time
            
            # 결과 처리
            for j, (path, output) in enumerate(zip(batch_paths, outputs)):
                generated_text = output.outputs[0].text
                
                # 결과 후처리
                ans = normalize("NFKC", generated_text).replace("\u200b", "").strip()

                # 메모리 사용량은 추론 후 최대값으로 기록
                max_gpu_mem = max(pre_inference_gpu_mem, post_inference_gpu_mem)
                max_process_mem = max(pre_inference_process_mem, post_inference_process_mem)

                wr.writerow([path.name, ans, f"{inference_time/len(batch_paths):.3f}", f"{max_gpu_mem:.1f}", f"{max_process_mem:.1f}"])   # ▼ CSV 실시간 기록
                f_csv.flush()                   #   └─ 즉시 디스크 반영

                results.append({
                    "image": path.name, 
                    "answer": ans,
                    "inference_time_sec": round(inference_time/len(batch_paths), 3),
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
        "vllm_tensor_parallel_size": args.tensor_parallel_size,
        "vllm_gpu_memory_utilization": args.gpu_memory_utilization,
        "vllm_max_model_len": args.max_model_len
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
    
    # vLLM 특화 성능 정보
    if args.tensor_parallel_size > 1:
        print(f"🚀 vLLM 분산 처리:")
        print(f"   • 텐서 병렬: {args.tensor_parallel_size}개 GPU")
        print(f"   • GPU당 처리량: {(len(results)/total_inference_time)/args.tensor_parallel_size:.2f} images/sec/gpu")

if __name__ == "__main__":
    main() 
