#!/usr/bin/env python3
"""
Gemma 3 DeepSpeed QLoRA 파인튜닝 및 분산 추론 스크립트
- VLM 학습을 위해 이미지와 텍스트를 함께 처리하도록 수정
- 성능 모니터링 기능 추가
"""

import os
import json
import argparse
import logging
import warnings
import time
import psutil
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from PIL import Image

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
import transformers
from transformers import (
    AutoTokenizer,
    AutoProcessor, # AutoProcessor 추가
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    TrainingArguments,
    TrainerCallback,
    set_seed
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset, Dataset as HFDataset
import deepspeed

from knockknock import discord_sender
from dotenv import load_dotenv
import wandb

load_dotenv('/home/lji/OCR/.env')
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

warnings.filterwarnings("ignore")

def setup_logging():
    """분산 환경에서 주프로세스에서만 로깅하도록 설정"""
    # DeepSpeed/DDP 환경에서 프로세스 랭크 확인
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    # 주프로세스 판단: LOCAL_RANK=0 또는 단일 GPU 환경
    is_main_process = (local_rank == 0) or (local_rank == -1 and world_size == 1)
    
    if is_main_process:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            force=True  # 기존 설정을 덮어쓰도록 강제
        )
    else:
        # 다른 프로세스는 WARNING 이상만 출력
        logging.basicConfig(
            level=logging.WARNING,
            format='%(asctime)s - %(levelname)s - %(message)s',
            force=True
        )
    
    return logging.getLogger(__name__)

def is_main_process():
    """주프로세스인지 확인하는 헬퍼 함수"""
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    return (local_rank == 0) or (local_rank == -1 and world_size == 1)

# 임시 logger (분산 초기화 전)
logger = logging.getLogger(__name__)

# ==================== 성능 모니터링 함수들 ====================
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
                logger.warning(f"⚠️ GPU {actual_idx} 정보 가져오기 실패: {e}")
                # 개별 GPU 실패는 전체 모니터링을 중단하지 않음
                continue
                
        return nvidia_memory
        
    except ImportError:
        logger.warning("⚠️ pynvml이 설치되지 않음. pip install pynvml로 설치하면 정확한 VRAM 측정 가능")
        return {}
    except Exception as e:
        logger.warning(f"⚠️ nvidia-smi 정보 가져오기 실패: {e}")
        return {}

def get_gpu_memory_mb():
    """Multi-GPU 환경에서 실제 사용 가능한 모든 GPU의 메모리 사용량을 MB 단위로 반환"""
    nvidia_memory = get_nvidia_smi_memory()
    if nvidia_memory:
        return sum(gpu_info["used_mb"] for gpu_info in nvidia_memory.values())
    
    # fallback to PyTorch
    if not torch.cuda.is_available():
        return 0
    virtual_indices, _ = get_available_gpu_indices()
    total_memory = 0
    for virtual_idx in virtual_indices:
        with torch.cuda.device(virtual_idx):
            total_memory += torch.cuda.memory_allocated() / 1024 / 1024
    return total_memory

def get_gpu_memory_per_device():
    """각 GPU별 메모리 사용량을 딕셔너리로 반환"""
    if not torch.cuda.is_available():
        return {}
    
    nvidia_memory = get_nvidia_smi_memory()
    virtual_indices, actual_indices = get_available_gpu_indices()
    memory_per_gpu = {}
    
    for virtual_idx, actual_idx in zip(virtual_indices, actual_indices):
        with torch.cuda.device(virtual_idx):
            torch_allocated = torch.cuda.memory_allocated() / 1024 / 1024
            torch_reserved = torch.cuda.memory_reserved() / 1024 / 1024
            total = torch.cuda.get_device_properties(virtual_idx).total_memory / 1024 / 1024
            gpu_name = torch.cuda.get_device_name(virtual_idx)
            
            nvidia_info = nvidia_memory.get(f"GPU_{actual_idx}")
            if nvidia_info:
                memory_per_gpu[f"GPU_{actual_idx}"] = {
                    "virtual_index": virtual_idx,
                    "actual_index": actual_idx,
                    "name": nvidia_info["name"],
                    "nvidia_used_mb": nvidia_info["used_mb"],
                    "nvidia_total_mb": nvidia_info["total_mb"],
                    "nvidia_usage_percent": nvidia_info["usage_percent"],
                    "torch_allocated_mb": torch_allocated,
                    "torch_reserved_mb": torch_reserved,
                    "torch_total_mb": total,
                }
            else:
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

def get_process_memory_mb():
    """현재 프로세스의 메모리 사용량을 MB 단위로 반환"""
    return psutil.Process().memory_info().rss / 1024 / 1024

def print_gpu_memory_status(title: str = "GPU 메모리 상태"):
    """GPU 메모리 상태를 출력 (주프로세스에서만)"""
    # 분산 환경에서 주프로세스에서만 출력
    if not is_main_process():
        return
        
    gpu_memory_total = get_gpu_memory_mb()
    process_memory = get_process_memory_mb()
    gpu_memory_per_device = get_gpu_memory_per_device()
    
    logger.info(f"▣ {title}")
    logger.info(f"   • 총 GPU 메모리: {gpu_memory_total:.1f}MB")
    logger.info(f"   • 프로세스 메모리: {process_memory:.1f}MB")
    
    if len(gpu_memory_per_device) > 1:
        logger.info("   • GPU별 상세:")
        for gpu_key, memory_info in gpu_memory_per_device.items():
            actual_idx = memory_info['actual_index']
            virtual_idx = memory_info['virtual_index']
            gpu_name = memory_info['name']
            
            if 'nvidia_used_mb' in memory_info:
                used = memory_info['nvidia_used_mb']
                total = memory_info['nvidia_total_mb']
                usage = memory_info['nvidia_usage_percent']
                torch_alloc = memory_info['torch_allocated_mb']
                torch_reserved = memory_info['torch_reserved_mb']
                
                if actual_idx != virtual_idx:
                    logger.info(f"     - GPU {actual_idx} (가상 {virtual_idx}): {used:.1f}MB/{total:.1f}MB ({usage:.1f}%) - {gpu_name}")
                    logger.info(f"       PyTorch: {torch_alloc:.1f}MB allocated, {torch_reserved:.1f}MB reserved")
                else:
                    logger.info(f"     - GPU {actual_idx}: {used:.1f}MB/{total:.1f}MB ({usage:.1f}%) - {gpu_name}")
                    logger.info(f"       PyTorch: {torch_alloc:.1f}MB allocated, {torch_reserved:.1f}MB reserved")
            else:
                used = memory_info['allocated_mb']
                reserved = memory_info['reserved_mb']
                total = memory_info['total_mb']
                usage = memory_info['usage_percent']
                
                if actual_idx != virtual_idx:
                    logger.info(f"     - GPU {actual_idx} (가상 {virtual_idx}): {used:.1f}MB/{total:.1f}MB ({usage:.1f}%) - {gpu_name}")
                else:
                    logger.info(f"     - GPU {actual_idx}: {used:.1f}MB/{total:.1f}MB ({usage:.1f}%) - {gpu_name}")

class TrainingMonitorCallback(TrainerCallback):
    """훈련 중 성능 모니터링을 위한 콜백"""
    
    def __init__(self, log_interval: int = 10):
        self.log_interval = log_interval
        self.step_times = []
        self.gpu_memories = []
        self.process_memories = []
        self.training_start_time = None
        
    def on_train_begin(self, args, state, control, **kwargs):
        self.training_start_time = time.time()
        if is_main_process():
            logger.info("🚀 훈련 시작 - 성능 모니터링 활성화")
        print_gpu_memory_status("훈련 시작 시 메모리")
        
    def on_step_begin(self, args, state, control, **kwargs):
        if hasattr(self, '_step_start_time'):
            return
        self._step_start_time = time.time()
        
    def on_step_end(self, args, state, control, **kwargs):
        if not hasattr(self, '_step_start_time'):
            return
            
        step_time = time.time() - self._step_start_time
        self.step_times.append(step_time)
        
        # 메모리 사용량 기록
        gpu_memory = get_gpu_memory_mb()
        process_memory = get_process_memory_mb()
        self.gpu_memories.append(gpu_memory)
        self.process_memories.append(process_memory)
        
        # 주기적으로 성능 정보 로깅 (주프로세스에서만)
        current_step = state.global_step
        if current_step > 0 and current_step % self.log_interval == 0:
            if is_main_process():
                avg_step_time = sum(self.step_times[-self.log_interval:]) / min(len(self.step_times), self.log_interval)
                current_gpu_mem = gpu_memory
                current_proc_mem = process_memory
                
                logger.info(f"📊 Step {current_step}: {avg_step_time:.3f}s/step, GPU: {current_gpu_mem:.1f}MB, Process: {current_proc_mem:.1f}MB")
        
        delattr(self, '_step_start_time')
        
    def on_epoch_end(self, args, state, control, **kwargs):
        current_epoch = state.epoch
        if self.training_start_time and is_main_process():
            elapsed_time = time.time() - self.training_start_time
            steps_in_epoch = len(self.step_times)
            if steps_in_epoch > 0:
                avg_step_time = sum(self.step_times[-steps_in_epoch:]) / steps_in_epoch
                max_gpu_memory = max(self.gpu_memories[-steps_in_epoch:]) if self.gpu_memories else 0
                max_process_memory = max(self.process_memories[-steps_in_epoch:]) if self.process_memories else 0
                
                logger.info(f"🎯 Epoch {int(current_epoch)} 완료:")
                logger.info(f"   • 경과 시간: {elapsed_time:.1f}초")
                logger.info(f"   • 평균 step 시간: {avg_step_time:.3f}초")
                logger.info(f"   • 최대 GPU 메모리: {max_gpu_memory:.1f}MB")
                logger.info(f"   • 최대 프로세스 메모리: {max_process_memory:.1f}MB")
                
        print_gpu_memory_status(f"Epoch {int(current_epoch)} 완료 후 메모리")
        
    def on_train_end(self, args, state, control, **kwargs):
        if self.training_start_time and is_main_process():
            total_training_time = time.time() - self.training_start_time
            total_steps = len(self.step_times)
            avg_step_time = sum(self.step_times) / total_steps if total_steps > 0 else 0
            max_gpu_memory = max(self.gpu_memories) if self.gpu_memories else 0
            max_process_memory = max(self.process_memories) if self.process_memories else 0
            
            logger.info("🏁 훈련 완료 - 성능 요약:")
            logger.info(f"   • 총 훈련 시간: {total_training_time:.1f}초 ({total_training_time/60:.1f}분)")
            logger.info(f"   • 총 스텝 수: {total_steps}")
            logger.info(f"   • 평균 step 시간: {avg_step_time:.3f}초")
            logger.info(f"   • 최대 GPU 메모리: {max_gpu_memory:.1f}MB")
            logger.info(f"   • 최대 프로세스 메모리: {max_process_memory:.1f}MB")
            logger.info(f"   • 처리량: {total_steps/total_training_time:.2f} steps/sec")
            
            print_gpu_memory_status("훈련 완료 후 메모리")
            
            # 성능 메트릭을 JSON으로 저장 (주프로세스에서만)
            performance_metrics = {
                "total_training_time_sec": round(total_training_time, 2),
                "total_steps": total_steps,
                "avg_step_time_sec": round(avg_step_time, 3),
                "max_gpu_memory_mb": round(max_gpu_memory, 1),
                "max_process_memory_mb": round(max_process_memory, 1),
                "throughput_steps_per_sec": round(total_steps/total_training_time, 2),
                "gpu_memory_per_device": get_gpu_memory_per_device(),
                "step_times": [round(t, 3) for t in self.step_times],
                "gpu_memories": [round(m, 1) for m in self.gpu_memories],
                "process_memories": [round(m, 1) for m in self.process_memories]
            }
            
            # 성능 메트릭 파일 저장
            metrics_file = os.path.join(args.output_dir, "training_performance_metrics.json")
            os.makedirs(args.output_dir, exist_ok=True)
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(performance_metrics, f, ensure_ascii=False, indent=2)
            logger.info(f"📈 성능 메트릭이 {metrics_file}에 저장되었습니다")

@dataclass
class ModelArguments:
    """모델 관련 인수"""
    model_name_or_path: str = field(
        default="google/gemma-3-12b-pt",
        metadata={"help": "사용할 모델 경로 또는 이름"}
    )
    processor_name_or_path: str = field(
        default="google/gemma-3-12b-it",
        metadata={"help": "사용할 토크나이저 경로 또는 이름"}
    )
    use_flash_attention: bool = field(
        default=False,
        metadata={"help": "Flash Attention 2 사용 여부"}
    )
    trust_remote_code: bool = field(
        default=True,
        metadata={"help": "원격 코드 신뢰 여부"}
    )

@dataclass 
class DataArguments:
    """데이터 관련 인수"""
    data_path: str = field(
        default="..",
        metadata={"help": "데이터셋 JSON 파일과 이미지 폴더가 있는 상위 경로"}
    )
    dataset_path: str = field(
        default="finetuning_dataset/finetuning_labels.json",
        metadata={"help": "파인튜닝 데이터셋 경로"}
    )
    max_seq_length: int = field(
        default=512,
        metadata={"help": "최대 시퀀스 길이"}
    )
    num_samples: int = field(
        default=-1,
        metadata={"help": "사용할 샘플 수 (-1은 전체)"}
    )

@dataclass
class DeepSpeedArguments:
    """DeepSpeed 관련 인수"""
    deepspeed_config: str = field(
        default="",
        metadata={"help": "DeepSpeed 설정 파일 경로"}
    )

@dataclass
class QuantizationArguments:
    """양자화 관련 인수"""
    quantization: str = field(
        default="4bit",
        metadata={"help": "양자화 타입 (none, 4bit, 8bit)"}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "4bit 양자화 타입 (nf4, fp4)"}
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Double quantization 사용"}
    )
    compute_dtype: str = field(
        default="auto",
        metadata={"help": "계산 dtype (auto, bfloat16, float16, float32)"}
    )

@dataclass
class LoRAArguments:
    """LoRA 관련 인수"""
    use_lora: bool = field(default=True)
    lora_rank: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)
    target_modules: str = field(default="all-linear")
    bias: str = field(default="none")
    modules_to_save: List[str] = field(default_factory=lambda: ["lm_head", "embed_tokens"])

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# Google 공식 튜토리얼 기반 유틸리티 함수
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
def process_vision_info(messages: list[dict]) -> list[Image.Image]:
    """메시지에서 이미지를 추출하는 함수 (Google 공식 튜토리얼)"""
    image_inputs = []
    # 각 대화를 순회
    for msg in messages:
        # content를 가져오기 (리스트인지 확인)
        content = msg.get("content", [])
        if not isinstance(content, list):
            content = [content]

        # 각 content 요소에서 이미지 확인 - type이 "image"인 경우만 처리
        for element in content:
            if isinstance(element, dict) and element.get("type") == "image":
                # 이미지를 가져오고 RGB로 변환
                image = element.get("image")
                
                if image is None:
                    raise ValueError(f"이미지가 None입니다. 메시지: {msg}, 요소: {element}")
                
                if not hasattr(image, 'convert'):
                    raise ValueError(f"이미지 객체가 PIL Image가 아닙니다. 타입: {type(image)}, 값: {image}")
                
                image_inputs.append(image.convert("RGB"))
    return image_inputs

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 데이터셋 처리 수정 1: VLMDataset 클래스 정의
# - 기존 TextOnlyDataset을 대체하여 이미지와 텍스트를 함께 로드합니다.
# - 시스템 메시지 추가
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
class VLMDataset(Dataset):
    """VLM 학습을 위해 이미지와 텍스트를 로드하는 데이터셋"""
    def __init__(self, data_path: str, dataset_path: str, num_samples: int = -1):
        self.data_path = data_path
        full_dataset_path = os.path.join(data_path, dataset_path)

        try:
            with open(full_dataset_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
        except FileNotFoundError:
            logger.error(f"데이터셋 JSON 파일을 찾을 수 없습니다: {full_dataset_path}")
            raise
        
        if num_samples > 0:
            self.data = self.data[:num_samples]
            
        logger.info(f"로드된 데이터셋 크기: {len(self.data)}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        instruction = item.get('question', '')
        output = item.get('answer', '')
        image_filename = item.get('image_path')

        if not image_filename:
            raise ValueError(f"데이터 인덱스 {idx}에 'image_path' 키가 없습니다.")

        # 경로 처리 - 절대 경로는 그대로 사용, 상대 경로는 data_path 기준으로 처리
        if os.path.isabs(image_filename):
            image_path = image_filename
        else:
            image_path = os.path.join(self.data_path, image_filename)
        
        # 이미지 파일 존재 확인
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"이미지 파일이 존재하지 않습니다: {image_path}")
        
        # 분산 학습에서 이미지 로딩을 더 안전하게 처리
        image = None
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with Image.open(image_path) as img:
                    # 이미지를 메모리에 완전히 로드
                    image = img.convert("RGB").copy()
                    
                if image is None:
                    raise ValueError(f"이미지 로드 실패: {image_path}")
                    
                # 이미지 크기 확인
                if image.size[0] == 0 or image.size[1] == 0:
                    raise ValueError(f"이미지 크기가 0입니다: {image_path}")
                
                break  # 성공시 루프 종료
                
            except Exception as e:
                if attempt == max_retries - 1:  # 마지막 시도
                    raise RuntimeError(f"이미지 로드 중 에러 발생 (인덱스: {idx}, 경로: {image_path}, 시도: {attempt+1}): {e}")
                else:
                    logger.warning(f"이미지 로드 재시도 (인덱스: {idx}, 시도: {attempt+1}): {e}")
                    import time
                    time.sleep(0.1)  # 짧은 대기
        
        # Google 공식 튜토리얼 방식: 시스템 메시지 포함
        system_message = "You are an expert OCR assistant that can read and interpret text from images accurately."
        
        # VLM을 위한 메시지 형태로 데이터 구성 (Google 공식 튜토리얼 방식)
        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": system_message}]},
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction}
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": output}
                ]}
            ]
        }

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# Google 공식 튜토리얼 기반 Data Collator 함수
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
def create_collate_fn(processor):
    """Google 공식 튜토리얼 기반 데이터 콜레이터 팩토리"""
    def collate_fn(examples):
        """Google 공식 튜토리얼 기반 데이터 콜레이터"""
        texts = []
        images = []
        for example in examples:
            image_inputs = process_vision_info(example["messages"])
            text = processor.apply_chat_template(
                example["messages"], add_generation_prompt=False, tokenize=False
            )
            texts.append(text.strip())
            images.append(image_inputs)

        # 텍스트와 이미지를 토큰화하고 처리
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)

        # 라벨은 input_ids이고, 패딩 토큰과 이미지 토큰을 손실 계산에서 마스킹
        labels = batch["input_ids"].clone()

        # 이미지 토큰 마스킹
        try:
            image_token_id = [
                processor.tokenizer.convert_tokens_to_ids(
                    processor.tokenizer.special_tokens_map["boi_token"]
                )
            ]
            # 손실 계산에서 마스킹할 토큰들
            labels[labels == processor.tokenizer.pad_token_id] = -100
            labels[labels == image_token_id] = -100
            labels[labels == 262144] = -100  # 추가 이미지 토큰
        except (KeyError, AttributeError):
            # 토큰 ID를 찾을 수 없는 경우 패딩 토큰만 마스킹
            raise

        batch["labels"] = labels
        return batch
    
    return collate_fn


def get_quantization_config(quant_args: QuantizationArguments) -> Optional[BitsAndBytesConfig]:
    """양자화 설정 생성"""
    if quant_args.quantization == "none":
        logger.info("양자화 비활성화")
        return None
    if quant_args.compute_dtype == "auto":
        if torch.cuda.is_available():
            if torch.cuda.get_device_capability()[0] >= 8:
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = torch.float16
        else:
            compute_dtype = torch.float32
    else:
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        compute_dtype = dtype_map[quant_args.compute_dtype]
    if quant_args.quantization == "4bit":
        logger.info(f"4비트 양자화 활성화 (타입: {quant_args.quant_type}, compute_dtype: {compute_dtype})")
        return BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=quant_args.double_quant,
            bnb_4bit_quant_type=quant_args.quant_type, bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_storage=compute_dtype,
        )
    elif quant_args.quantization == "8bit":
        logger.info(f"8비트 양자화 활성화 (compute_dtype: {compute_dtype})")
        return BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_has_fp16_weight=False,
        )
    else:
        raise ValueError(f"지원하지 않는 양자화 타입: {quant_args.quantization}")

def create_model_and_processor(model_args: ModelArguments, quant_args: QuantizationArguments):
    """모델과 프로세서 생성"""
    logger.info(f"모델 로딩 중: {model_args.model_name_or_path}")
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        logger.info(f"{torch_dtype} 사용")
    else:
        torch_dtype = torch.float32
        logger.info("Float32 사용 (CPU 모드)")
    
    quantization_config = get_quantization_config(quant_args)
    
    model_kwargs = {
        "torch_dtype": torch_dtype, "device_map": None,
        "trust_remote_code": model_args.trust_remote_code,
        "attn_implementation": "flash_attention_2" if model_args.use_flash_attention else "eager"
    }
    if quantization_config:
        model_kwargs["quantization_config"] = quantization_config
    
    model = AutoModelForImageTextToText.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    
    logger.info(f"프로세서 로딩 중: {model_args.processor_name_or_path}")
    processor = AutoProcessor.from_pretrained(model_args.processor_name_or_path)

    if "pt" in model_args.model_name_or_path:
        it_tokenizer = AutoTokenizer.from_pretrained(model_args.processor_name_or_path, use_fast=False)
        processor.tokenizer = it_tokenizer

    logger.info(f"모델 매개변수 수: {model.num_parameters():,}")
    return model, processor

def create_peft_config(lora_args: LoRAArguments):
    """PEFT (LoRA) 설정 생성"""
    if not lora_args.use_lora: return None
    peft_config = LoraConfig(
        lora_alpha=lora_args.lora_alpha, lora_dropout=lora_args.lora_dropout,
        r=lora_args.lora_rank, bias=lora_args.bias,
        target_modules=lora_args.target_modules, task_type=TaskType.CAUSAL_LM,
        modules_to_save=lora_args.modules_to_save  # Google 공식 튜토리얼 방식
    )
    logger.info(f"LoRA 설정: rank={lora_args.lora_rank}, alpha={lora_args.lora_alpha}")
    return peft_config

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 데이터셋 처리 수정 3: prepare_dataset 함수 수정
# - VLMDataset을 사용하도록 변경합니다.
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
def prepare_dataset(data_args: DataArguments):
    """데이터셋 준비"""
    dataset = VLMDataset(
        data_path=data_args.data_path,
        dataset_path=data_args.dataset_path,
        num_samples=data_args.num_samples
    )
    
    # 분산 학습에서 PIL Image 처리를 위해 HFDataset 변환 없이 직접 분할
    dataset_size = len(dataset)
    train_size = int(dataset_size * 0.9)
    
    # 인덱스 생성 및 셔플
    import random
    random.seed(42)
    indices = list(range(dataset_size))
    random.shuffle(indices)
    
    # 훈련/검증 인덱스 분할
    train_indices = indices[:train_size]
    eval_indices = indices[train_size:]
    
    # 서브셋 데이터셋 생성
    from torch.utils.data import Subset
    train_dataset = Subset(dataset, train_indices)
    eval_dataset = Subset(dataset, eval_indices)
    
    logger.info(f"훈련 샘플: {len(train_dataset)}")
    logger.info(f"검증 샘플: {len(eval_dataset)}")
    return train_dataset, eval_dataset

@discord_sender(webhook_url=WEBHOOK_URL)
def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description="Gemma 3 VLM DeepSpeed QLoRA 파인튜닝")
    
    # 모델 인수
    parser.add_argument("--model_name_or_path", type=str, default="google/gemma-3-12b-pt")
    parser.add_argument("--processor_name_or_path", type=str, default="google/gemma-3-12b-it")
    parser.add_argument("--use_flash_attention", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    
    # 데이터 인수  
    parser.add_argument("--data_path", type=str, default="..")
    parser.add_argument("--dataset_path", type=str, default="finetuning_dataset/finetuning_labels.json")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--num_samples", type=int, default=-1)
    
    # 훈련 인수
    parser.add_argument("--output_dir", type=str, default="./gemma3-vlm-qlora")
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", type=str, default="steps")
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_strategy", type=str, default="steps")
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--fp16", action="store_true")
    
    # DeepSpeed 인수
    parser.add_argument("--deepspeed", type=str, default="")
    
    # 양자화 인수
    parser.add_argument("--quantization", type=str, default="4bit", choices=["none", "4bit", "8bit"])
    parser.add_argument("--quant_type", type=str, default="nf4", choices=["nf4", "fp4"])
    parser.add_argument("--double_quant", action="store_true", default=True)
    
    # LoRA 인수
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    parser.add_argument("--local_rank", type=int, default=-1, help="DeepSpeed local rank")
    parser.add_argument("--merge_model", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="gemma3-vlm-finetuning", help="Wandb 프로젝트 이름")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb 실행 이름 (None이면 자동 생성)")
    
    args = parser.parse_args()
    
    # 분산 학습 환경에서 더 안전한 처리
    if args.local_rank != -1:
        torch.cuda.set_device(args.local_rank)
        # 분산 초기화 전 로그는 주프로세스에서만 출력
        if is_main_process():
            print(f"초기화 중 - local_rank: {args.local_rank}")
    
    # 분산 초기화 후 로깅 설정
    logger = setup_logging()
    
    set_seed(42)
    
    model_args = ModelArguments(
        model_name_or_path=args.model_name_or_path,
        processor_name_or_path=args.processor_name_or_path,
        use_flash_attention=args.use_flash_attention,
        trust_remote_code=args.trust_remote_code
    )
    
    data_args = DataArguments(
        data_path=args.data_path,
        dataset_path=args.dataset_path,
        max_seq_length=args.max_seq_length,
        num_samples=args.num_samples
    )
    
    quant_args = QuantizationArguments(quantization=args.quantization, quant_type=args.quant_type, double_quant=args.double_quant)
    
    lora_args = LoRAArguments(
        use_lora=args.use_lora, lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout
    )
    
    # 전체 파인튜닝 시작 시간 기록
    total_start_time = time.time()
    
    logger.info("=== Gemma 3 VLM 파인튜닝 시작 ===")
    
    # Wandb 초기화 (주프로세스에서만)
    if is_main_process():
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name if args.wandb_run_name else f"finetune-{args.model_name_or_path.replace('/', '-')}-{time.strftime('%Y%m%d-%H%M%S')}",
            config={
                "model_name": args.model_name_or_path,
                "processor_name": args.processor_name_or_path,
                "learning_rate": args.learning_rate,
                "batch_size": args.per_device_train_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "num_train_epochs": args.num_train_epochs,
                "max_seq_length": args.max_seq_length,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "quantization": args.quantization,
                "use_flash_attention": args.use_flash_attention,
                "deepspeed": args.deepspeed,
                "data_path": args.data_path,
                "dataset_path": args.dataset_path,
                "num_samples": args.num_samples,
            }
        )
        logger.info("▣ Wandb 초기화 완료")
    
    # GPU 환경 정보 출력
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if visible_devices:
        logger.info(f"▣ CUDA_VISIBLE_DEVICES: {visible_devices}")
    else:
        logger.info("▣ CUDA_VISIBLE_DEVICES: 설정되지 않음 (모든 GPU 사용)")
    
    print_gpu_memory_status("파인튜닝 시작 전 메모리")
    
    # 모델 로딩 시작
    logger.info("▣ 모델 로딩 시작...")
    model_load_start = time.time()
    model, processor = create_model_and_processor(model_args, quant_args)
    model_load_time = time.time() - model_load_start
    logger.info(f"▣ 모델 로딩 완료 ({model_load_time:.2f}초)")
    
    print_gpu_memory_status("모델 로딩 후 메모리")
    
    # 데이터셋 준비 시작
    logger.info("▣ 데이터셋 준비 시작...")
    dataset_prep_start = time.time()
    train_dataset, eval_dataset = prepare_dataset(data_args)
    dataset_prep_time = time.time() - dataset_prep_start
    logger.info(f"▣ 데이터셋 준비 완료 ({dataset_prep_time:.2f}초)")
    
    print_gpu_memory_status("데이터셋 준비 후 메모리")
    
    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    # 데이터셋 처리 수정 4: DataCollator 인스턴스 생성 및 Trainer에 전달
    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    data_collator = create_collate_fn(processor)
    peft_config = create_peft_config(lora_args)
    
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=False,
        optim="adamw_torch_fused",
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        learning_rate=args.learning_rate,
        bf16=args.bf16 and torch.cuda.is_available(),
        fp16=args.fp16 and torch.cuda.is_available(),
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="constant",
        push_to_hub=False,
        report_to="wandb",
        deepspeed=args.deepspeed,
        remove_unused_columns=False,  # Google 공식 튜토리얼 방식
        max_seq_length=args.max_seq_length,  # 최대 시퀀스 길이 설정
        packing=False,  # VLM 학습에서는 패킹 비활성화
        dataset_text_field="",  # Google 공식 튜토리얼: 빈 문자열
        dataset_kwargs={"skip_prepare_dataset": True},  # Google 공식 튜토리얼 방식
        # gradient_checkpointing_kwargs={"use_reentrant": False},  # Google 공식 튜토리얼 방식
        dataloader_num_workers=0,  # 분산 학습에서 PIL Image 처리를 위해 0으로 설정
    )
    
    # 성능 모니터링 콜백 생성
    monitor_callback = TrainingMonitorCallback(log_interval=training_args.logging_steps)
    
    # VLM 학습을 위한 SFTTrainer 초기화 (Google 공식 튜토리얼 방식)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        processing_class=processor,  # Google 공식 튜토리얼 방식
        data_collator=data_collator,
        callbacks=[monitor_callback],  # 성능 모니터링 콜백 추가
    )
    
    logger.info("훈련 시작...")
    training_start = time.time()
    trainer.train()
    training_time = time.time() - training_start
    
    logger.info("모델 저장 중...")
    save_start = time.time()
    trainer.save_model()
    processor.save_pretrained(trainer.args.output_dir)
    save_time = time.time() - save_start
    logger.info(f"모델 저장 완료 ({save_time:.2f}초)")
    
    logger.info(f"훈련 완료! 모델이 {trainer.args.output_dir}에 저장되었습니다.")
    
    # LoRA 어댑터를 원본 모델에 병합하여 저장 (주프로세스에서만)
    merge_time = 0
    if args.merge_model:
        # 분산 환경에서 배리어 전 동기화
        if dist.is_initialized():
            dist.barrier()
        
        if is_main_process():
            merged_output_dir = trainer.args.output_dir.replace("qlora", "merged")
            logger.info(f"병합된 모델 저장 중: {merged_output_dir}")
            merge_start = time.time()
            
            try:
                # PEFT 모델에서 LoRA 어댑터를 원본 모델에 병합
                if hasattr(trainer.model, 'merge_and_unload'):
                    merged_model = trainer.model.merge_and_unload()
                else:
                    # 일반적인 PEFT 모델인 경우
                    from peft import PeftModel
                    if isinstance(trainer.model, PeftModel):
                        merged_model = trainer.model.merge_and_unload()
                    else:
                        logger.warning("PEFT 모델이 아니므로 병합을 건너뜁니다.")
                        merged_model = None
                
                if merged_model is not None:
                    # 병합된 모델과 프로세서를 저장
                    os.makedirs(merged_output_dir, exist_ok=True)
                    merged_model.save_pretrained(merged_output_dir)
                    processor.save_pretrained(merged_output_dir)
                    
                    merge_time = time.time() - merge_start
                    logger.info(f"병합된 모델이 {merged_output_dir}에 저장되었습니다 ({merge_time:.2f}초)")
                    
                    # 메모리 정리
                    del merged_model
                    torch.cuda.empty_cache()
                else:
                    logger.warning("모델 병합이 실패했습니다.")
                    
            except Exception as e:
                logger.error(f"모델 병합 중 오류 발생: {e}")
                merge_time = 0
        
        # 병합 완료 후 모든 프로세스 동기화
        if dist.is_initialized():
            dist.barrier()
    
    # 전체 파인튜닝 성능 요약 (주프로세스에서만)
    total_time = time.time() - total_start_time
    if is_main_process():
        logger.info("🎉 HuggingFace 파인튜닝 전체 성능 요약:")
        logger.info(f"   • 전체 소요 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")
        logger.info(f"   • 모델 로딩 시간: {model_load_time:.2f}초")
        logger.info(f"   • 데이터셋 준비 시간: {dataset_prep_time:.2f}초")
        logger.info(f"   • 실제 훈련 시간: {training_time:.1f}초 ({training_time/60:.1f}분)")
        logger.info(f"   • 모델 저장 시간: {save_time:.2f}초")
        if args.merge_model:
            logger.info(f"   • 모델 병합 시간: {merge_time:.2f}초")
    
        print_gpu_memory_status("파인튜닝 완전 종료 후 메모리")
        
        # 전체 성능 메트릭 저장 (주프로세스에서만)
        final_performance_summary = {
            "total_finetuning_time_sec": round(total_time, 2),
            "model_load_time_sec": round(model_load_time, 2),
            "dataset_prep_time_sec": round(dataset_prep_time, 2),
            "training_time_sec": round(training_time, 2),
            "model_save_time_sec": round(save_time, 2),
            "model_merged": args.merge_model,
            "model_merge_time_sec": round(merge_time, 2) if args.merge_model else 0,
            "final_gpu_memory_per_device": get_gpu_memory_per_device(),
            "final_process_memory_mb": round(get_process_memory_mb(), 1),
        }
        
        # 전체 성능 요약 파일 저장
        summary_file = os.path.join(trainer.args.output_dir, "finetuning_performance_summary.json")
        os.makedirs(trainer.args.output_dir, exist_ok=True)
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(final_performance_summary, f, ensure_ascii=False, indent=2)
        logger.info(f"📊 전체 성능 요약이 {summary_file}에 저장되었습니다")
    
    # Wandb 종료 (주프로세스에서만)
    if is_main_process():
        wandb.finish()
        logger.info("▣ Wandb 로깅 종료")
    
    # 분산 학습에서 최종 동기화 - 모든 프로세스가 함께 종료
    if dist.is_initialized():
        dist.barrier()
    
    if 'model' in locals(): del model
    if 'trainer' in locals(): del trainer
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()