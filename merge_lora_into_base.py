#!/usr/bin/env python3
"""
이미 학습된 LoRA 어댑터를 기본 모델에 병합해 단일 모델로 저장하는 스크립트
- finetune_pt_lora.py의 로딩/프로세서 구성 스타일을 최대한 일치
"""

import os
import time
import argparse
import logging
import torch
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    AutoModelForImageTextToText,
)
from peft import PeftModel


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        force=True
    )
    return logging.getLogger(__name__)


def choose_torch_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def load_base_model_and_processor(model_name_or_path: str,
                                  processor_name_or_path: str,
                                  use_flash_attention: bool,
                                  trust_remote_code: bool):
    logger = logging.getLogger(__name__)
    torch_dtype = choose_torch_dtype()

    logger.info(f"기본 모델 로딩: {model_name_or_path} (dtype={torch_dtype})")
    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        device_map=None,
        trust_remote_code=trust_remote_code,
        attn_implementation="flash_attention_2" if use_flash_attention else "eager",
    )

    logger.info(f"프로세서 로딩: {processor_name_or_path}")
    processor = AutoProcessor.from_pretrained(processor_name_or_path)

    # finetune_pt_lora.py의 토크나이저 교체 규칙 반영
    if "pt" in model_name_or_path:
        it_tokenizer = AutoTokenizer.from_pretrained(processor_name_or_path, use_fast=False)
        processor.tokenizer = it_tokenizer

    return model, processor


def merge_lora_into_model(base_model,
                          lora_adapter_path: str):
    logger = logging.getLogger(__name__)
    logger.info(f"LoRA 어댑터 로딩 및 병합: {lora_adapter_path}")
    peft_wrapped = PeftModel.from_pretrained(base_model, lora_adapter_path)
    merged_model = peft_wrapped.merge_and_unload()
    return merged_model


def main():
    parser = argparse.ArgumentParser(description="LoRA 어댑터를 기본 모델에 병합")

    parser.add_argument("--base_model", type=str, required=True,
                        help="기본 모델 경로 또는 HF 허브 이름 (예: google/gemma-3-12b-pt)")
    parser.add_argument("--processor", type=str, required=True,
                        help="프로세서/토크나이저 경로 또는 HF 허브 이름 (예: google/gemma-3-12b-it)")
    parser.add_argument("--lora_adapter", type=str, required=True,
                        help="학습된 LoRA 어댑터 디렉터리 경로")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="병합된 모델을 저장할 디렉터리")

    parser.add_argument("--use_flash_attention", action="store_true", default=False)
    parser.add_argument("--trust_remote_code", action="store_true", default=True)

    args = parser.parse_args()
    logger = setup_logging()

    start_time = time.time()

    model, processor = load_base_model_and_processor(
        model_name_or_path=args.base_model,
        processor_name_or_path=args.processor,
        use_flash_attention=args.use_flash_attention,
        trust_remote_code=args.trust_remote_code,
    )

    merge_start = time.time()
    merged = merge_lora_into_model(model, args.lora_adapter)
    merge_elapsed = time.time() - merge_start
    logger.info(f"병합 완료: {merge_elapsed:.2f}초")

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"병합 모델 저장: {args.output_dir}")
    merged.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    total_elapsed = time.time() - start_time
    logger.info(f"총 소요 시간: {total_elapsed:.2f}초")

    # 메모리 정리
    del merged
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()


