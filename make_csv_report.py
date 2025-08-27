#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VARCO VQA-OCR 평가 리포트 생성기
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
추가/변경 사항 (2025-05-21)
1. 번호판 문자열을 [지역명] + [숫자] + [가운데 한글] + [숫자] 로 분리
   ─ 지역명(region)·가운데 한글(middle)·숫자(digits) 각각 별도 평가
2. 지역명이 GT(정답)에 있을 때만 region_match 집계
3. 전체(모든 문자) Precision / Recall / F1 추가
4. 모든 지표를 <out_csv>.metrics.txt 로 별도 저장
5. 기존 --plot 옵션 그대로 (similarity 히스토그램 PNG)
6. 성능 지표 분석 추가 (추론 시간, GPU/시스템 메모리)
"""

import argparse
import csv
import json
import pathlib
import re
import statistics
from collections import Counter
from typing import List, Tuple, Dict, Any

# ───────────────────────── Regex 패턴 ───────────────────────── #
LEADING_HANGUL_RE  = re.compile(r'^([가-힣]+)')                # 지역명
MIDDLE_HANGUL_RE   = re.compile(r'\d+([가-힣]+)\d+$')          # 가운데 한글
DIGIT_PAT          = re.compile(r'\d+')
HANGUL_PAT         = re.compile(r'[가-힣]')

# ──────────────────── 전처리 / 분해 함수 ───────────────────── #
def clean_model_output(text: str) -> str:
    """
    모델 출력에서 토큰과 불필요한 문자 제거
    - 특수 토큰 제거 (<|im_start|>, <|im_end|>, <pad>, [INST], </INST> 등)
    - 영어 및 특수문자 제거
    - 띄어쓰기, 줄바꿈 제거
    - 한글과 숫자만 남김
    """
    if not text:
        return ""
    
    # 일반적인 LLM 토큰들 제거
    tokens_to_remove = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<pad>", "</pad>", "<unk>", "</unk>",
        "[INST]", "[/INST]", "<s>", "</s>",
        "<bos>", "<eos>", "assistant", "user",
        "번호판", "번호는", "입니다", "입니다.", "이다", "이다.",
        ":", "：", "Answer:", "답:", "답변:", "결과:",
        "번호판에", "적힌", "번호", "읽기", "인식", "결과"
    ]
    
    # 토큰 제거
    cleaned = text
    for token in tokens_to_remove:
        cleaned = cleaned.replace(token, "")
    
    # 정규식으로 추가 정리
    # 영어, 특수문자, 공백, 줄바꿈 등 제거
    # 한글(가-힣)과 숫자(0-9)만 남기기
    cleaned = re.sub(r'[^가-힣0-9]', '', cleaned)
    
    return cleaned.strip()

def extract_gt_from_filename(filename: str) -> str:
    """파일명에서 GT 문자열 추출(e.g., *_서울12가3456.jpg → 서울12가3456)"""
    return pathlib.Path(filename).stem.split("_")[-1]

def dissect_plate(plate: str) -> Tuple[str, str, str]:
    """
    번호판 → (region, middle_hangul, digits)
    region : 맨 앞 연속 한글 (없으면 "")
    middle : '숫자+한글+숫자' 패턴의 한글 부분 (없으면 "")
    digits : 모든 숫자만 이어붙인 문자열
    """
    region = LEADING_HANGUL_RE.match(plate)
    region = region.group(1) if region else ""

    rest = plate[len(region):]
    m     = MIDDLE_HANGUL_RE.search(rest)
    middle = m.group(1) if m else ""

    digits = "".join(DIGIT_PAT.findall(plate))
    return region, middle, digits

# ──────────────────────── 메트릭 함수 ─────────────────────── #
def levenshtein(a: str, b: str) -> int:
    """O(n·m) DP edit distance (UTF-8 safe)"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = prev if ca == cb else 1 + min(prev, dp[j], dp[j-1])
            prev, dp[j] = dp[j], cur
    return dp[-1]

def similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return round(1 - levenshtein(a, b) / max(len(a), len(b)), 3)

def char_prf(gt: str, pred: str) -> Tuple[int, int, int]:
    gt_c   = Counter(gt)
    pred_c = Counter(pred)
    tp = sum((gt_c & pred_c).values())
    fp = sum((pred_c - gt_c).values())
    fn = sum((gt_c - pred_c).values())
    return tp, fp, fn

def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2*p*r / (p + r) if p + r else 0.0
    return p, r, f

# ──────────────────────── 성능 분석 함수 ─────────────────── #
def analyze_performance(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """성능 지표 분석"""
    inference_times = [item.get("inference_time_sec", 0) for item in results]
    gpu_memories = [item.get("gpu_memory_mb", 0) for item in results]
    process_memories = [item.get("process_memory_mb", 0) for item in results]
    
    # 추론 시간 통계
    perf_stats = {}
    if inference_times and any(t > 0 for t in inference_times):
        perf_stats.update({
            "avg_inference_time": statistics.mean(inference_times),
            "median_inference_time": statistics.median(inference_times),
            "min_inference_time": min(inference_times),
            "max_inference_time": max(inference_times),
            "std_inference_time": statistics.stdev(inference_times) if len(inference_times) > 1 else 0,
        })
    
    # 메모리 사용량 통계
    if gpu_memories and any(m > 0 for m in gpu_memories):
        perf_stats.update({
            "avg_gpu_memory": statistics.mean(gpu_memories),
            "max_gpu_memory": max(gpu_memories),
            "min_gpu_memory": min(gpu_memories),
        })
    
    if process_memories and any(m > 0 for m in process_memories):
        perf_stats.update({
            "avg_process_memory": statistics.mean(process_memories),
            "max_process_memory": max(process_memories),
            "min_process_memory": min(process_memories),
        })
    
    return perf_stats

# ──────────────────────── CLI 파서 ────────────────────────── #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VARCO VQA-OCR 평가 리포트 생성기")
    p.add_argument("--pred_json", required=True, help="모델 출력 JSON 경로")
    p.add_argument("--out_csv",   required=True, help="결과 저장 CSV 경로")
    p.add_argument("--plot", action="store_true",
                   help="similarity 분포 히스토그램(PNG) 저장")
    return p

# ──────────────────────────── Main ─────────────────────────── #
def main() -> None:
    args = build_parser().parse_args()
    rows: List[List] = []

    # 누적 카운터
    total_exact = total_mid = total_region = total_digit = 0
    region_rows = 0                  # region이 존재한 표본 수

    tp_all = fp_all = fn_all = 0      # 전체 문자
    tp_h   = fp_h = fn_h = 0          # 모든 한글(지역+가운데) 문자
    tp_d   = fp_d = fn_d = 0          # 모든 숫자

    sims: List[float] = []

    with open(args.pred_json, encoding="utf-8") as f:
        data = json.load(f)

    # 새로운 JSON 구조 처리
    if isinstance(data, dict) and "results" in data:
        # 새로운 구조: {"performance_summary": {...}, "results": [...]}
        performance_summary = data.get("performance_summary", {})
        results = data["results"]
        print(f"📊 성능 요약 정보 발견: {len(performance_summary)} 항목")
    else:
        # 기존 구조: [{"image": ..., "answer": ...}, ...]
        performance_summary = {}
        results = data
        print("📊 기존 JSON 구조 감지")

    for item in results:
        img  = item["image"]
        pred_raw = item["answer"]  # 원본 출력 보존
        pred = clean_model_output(pred_raw)  # 정리된 출력 사용
        gt   = extract_gt_from_filename(img)

        # 분해
        r_gt, m_gt, d_gt = dissect_plate(gt)
        r_pd, m_pd, d_pd = dissect_plate(pred)

        # ① 일치 여부
        exact_match  = pred == gt
        mid_match    = m_gt == m_pd
        region_match = (r_gt == r_pd) if r_gt else None
        digit_match  = d_gt == d_pd

        # ② 문자 단위 PRF 누적
        tp, fp, fn = char_prf(gt, pred)
        tp_all += tp; fp_all += fp; fn_all += fn

        tp_h_i, fp_h_i, fn_h_i = char_prf("".join(HANGUL_PAT.findall(gt)),
                                          "".join(HANGUL_PAT.findall(pred)))
        tp_d_i, fp_d_i, fn_d_i = char_prf(d_gt, d_pd)
        tp_h += tp_h_i; fp_h += fp_h_i; fn_h += fn_h_i
        tp_d += tp_d_i; fp_d += fp_d_i; fn_d += fn_d_i

        # ③ 정확도 카운트
        if exact_match:  total_exact  += 1
        if mid_match:    total_mid    += 1
        if digit_match:  total_digit  += 1
        if region_match is not None:
            region_rows += 1
            if region_match:
                total_region += 1

        # ④ similarity
        sim = similarity(gt, pred)
        sims.append(sim)

        # ⑤ CSV 행 저장 (성능 지표 포함)
        inference_time = item.get("inference_time_sec", "")
        gpu_memory = item.get("gpu_memory_mb", "")
        process_memory = item.get("process_memory_mb", "")
        
        rows.append([
            img, gt, pred_raw, pred,
            exact_match,
            mid_match,
            region_match if region_match is not None else "",
            digit_match,
            sim,
            inference_time,
            gpu_memory,
            process_memory
        ])

    # ───────────── 결과 CSV ───────────── #
    out_csv = pathlib.Path(args.out_csv)
    with open(out_csv, "w", newline="", encoding="utf-8") as f_csv:
        w = csv.writer(f_csv)
        w.writerow([
            "image", "gt", "pred_raw", "pred_cleaned",
            "exact_match", "middle_hangul_match", "region_match",
            "digit_match", "similarity",
            "inference_time_sec", "gpu_memory_mb", "process_memory_mb"
        ])
        w.writerows(rows)

    # ───────────── 지표 계산 ───────────── #
    n = len(rows)
    acc_exact = total_exact / n
    acc_mid   = total_mid   / n
    acc_digit = total_digit / n
    acc_region = total_region / region_rows if region_rows else 0.0

    prec_all, rec_all, f1_all = prf(tp_all, fp_all, fn_all)
    prec_h,   rec_h,  f1_h   = prf(tp_h,   fp_h,   fn_h)
    prec_d,   rec_d,  f1_d   = prf(tp_d,   fp_d,   fn_d)
    mean_sim = statistics.mean(sims)

    # 성능 분석
    perf_stats = analyze_performance(results)

    # ───────────── 지표 파일 저장 ───────────── #
    metrics_path = out_csv.with_suffix(".metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as mf:
        def _w(key, val):
            mf.write(f"{key}\t{val}\n")

        # 기본 정확도 지표
        _w("samples", n)
        _w("exact_accuracy", f"{acc_exact:.4f}")
        _w("middle_hangul_accuracy", f"{acc_mid:.4f}")
        _w("region_accuracy", f"{acc_region:.4f}")
        _w("digit_accuracy", f"{acc_digit:.4f}")
        _w("overall_precision", f"{prec_all:.4f}")
        _w("overall_recall", f"{rec_all:.4f}")
        _w("overall_f1", f"{f1_all:.4f}")
        _w("hangul_precision", f"{prec_h:.4f}")
        _w("hangul_recall", f"{rec_h:.4f}")
        _w("hangul_f1", f"{f1_h:.4f}")
        _w("digit_precision", f"{prec_d:.4f}")
        _w("digit_recall", f"{rec_d:.4f}")
        _w("digit_f1", f"{f1_d:.4f}")
        _w("mean_similarity", f"{mean_sim:.4f}")
        
        # 성능 지표 추가
        if performance_summary:
            mf.write("\n# === 전체 성능 정보 ===\n")
            for key, value in performance_summary.items():
                if key == "gpu_memory_per_device":
                    # GPU별 메모리 정보는 별도 섹션으로 처리
                    continue
                _w(f"summary_{key}", str(value))
                
            # GPU별 메모리 정보 추가
            gpu_memory_per_device = performance_summary.get('gpu_memory_per_device', {})
            if gpu_memory_per_device:
                mf.write("\n# === GPU별 메모리 정보 ===\n")
                for gpu_name, memory_info in gpu_memory_per_device.items():
                    if isinstance(memory_info, dict):
                        actual_idx = memory_info.get('actual_index', 'N/A')
                        virtual_idx = memory_info.get('virtual_index', 'N/A')
                        gpu_device_name = memory_info.get('name', 'Unknown GPU')
                        
                        _w(f"{gpu_name}_actual_index", str(actual_idx))
                        _w(f"{gpu_name}_virtual_index", str(virtual_idx))
                        _w(f"{gpu_name}_device_name", gpu_device_name)
                        
                        # nvidia-smi 정보 우선 사용
                        if 'nvidia_used_mb' in memory_info:
                            nvidia_used = memory_info['nvidia_used_mb']
                            nvidia_total = memory_info['nvidia_total_mb']
                            torch_allocated = memory_info.get('torch_allocated_mb', 0)
                            torch_reserved = memory_info.get('torch_reserved_mb', 0)
                            
                            _w(f"{gpu_name}_nvidia_used_mb", f"{nvidia_used:.1f}")
                            _w(f"{gpu_name}_nvidia_total_mb", f"{nvidia_total:.1f}")
                            _w(f"{gpu_name}_nvidia_usage_percent", f"{memory_info.get('nvidia_usage_percent', 0):.1f}")
                            _w(f"{gpu_name}_torch_allocated_mb", f"{torch_allocated:.1f}")
                            _w(f"{gpu_name}_torch_reserved_mb", f"{torch_reserved:.1f}")
                        else:
                            # PyTorch 정보만 있는 경우
                            allocated = memory_info.get('allocated_mb', 0)
                            total = memory_info.get('total_mb', 0)
                            reserved = memory_info.get('reserved_mb', 0)
                            usage = memory_info.get('usage_percent', 0)
                            
                            _w(f"{gpu_name}_allocated_mb", f"{allocated:.1f}")
                            _w(f"{gpu_name}_total_mb", f"{total:.1f}")
                            _w(f"{gpu_name}_usage_percent", f"{usage:.1f}")
                            _w(f"{gpu_name}_reserved_mb", f"{reserved:.1f}")
        
        if perf_stats:
            mf.write("\n# === 추론 성능 통계 ===\n")
            for key, value in perf_stats.items():
                _w(key, f"{value:.4f}")

    # ───────────── similarity 히스토그램 ───────────── #
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            
            # Similarity 분포
            plt.figure(figsize=(12, 8))
            
            # 첫 번째 서브플롯: Similarity 분포
            plt.subplot(2, 2, 1)
            plt.hist(sims, bins=20, edgecolor="black")
            plt.title("Similarity (1 - NED) Distribution")
            plt.xlabel("similarity")
            plt.ylabel("count")
            
            # 두 번째 서브플롯: 추론 시간 분포 (있는 경우)
            if perf_stats.get("avg_inference_time"):
                plt.subplot(2, 2, 2)
                inference_times = [item.get("inference_time_sec", 0) for item in results if item.get("inference_time_sec")]
                if inference_times:
                    plt.hist(inference_times, bins=20, edgecolor="black", alpha=0.7)
                    plt.title("Inference Time Distribution")
                    plt.xlabel("inference time (sec)")
                    plt.ylabel("count")
            
            # 세 번째 서브플롯: GPU 메모리 분포 (있는 경우)
            if perf_stats.get("avg_gpu_memory"):
                plt.subplot(2, 2, 3)
                gpu_memories = [item.get("gpu_memory_mb", 0) for item in results if item.get("gpu_memory_mb")]
                if gpu_memories:
                    plt.hist(gpu_memories, bins=20, edgecolor="black", alpha=0.7, color='orange')
                    plt.title("GPU Memory Usage Distribution")
                    plt.xlabel("GPU memory (MB)")
                    plt.ylabel("count")
            
            # 네 번째 서브플롯: 정확도별 성능 (있는 경우)
            if perf_stats.get("avg_inference_time"):
                plt.subplot(2, 2, 4)
                # 정확도별 추론 시간 비교
                correct_times = [item.get("inference_time_sec", 0) for item in results 
                                if item.get("inference_time_sec") and clean_model_output(item["answer"]) == extract_gt_from_filename(item["image"])]
                incorrect_times = [item.get("inference_time_sec", 0) for item in results 
                                  if item.get("inference_time_sec") and clean_model_output(item["answer"]) != extract_gt_from_filename(item["image"])]
                
                if correct_times and incorrect_times:
                    plt.boxplot([correct_times, incorrect_times], labels=['Correct', 'Incorrect'])
                    plt.title("Inference Time by Accuracy")
                    plt.ylabel("inference time (sec)")
            
            plt.tight_layout()
            png_path = out_csv.with_suffix(".png")
            plt.savefig(png_path, dpi=150, bbox_inches="tight")
            print(f"📈 성능 차트 저장 → {png_path}")
        except ModuleNotFoundError:
            print("matplotlib 미설치 → --plot 무시")
        except Exception as e:
            print(f"차트 생성 오류: {e}")

    # ───────────── 최종 알림 ───────────── #
    print(f"✓ 결과 CSV:      {out_csv}")
    print(f"✓ 지표 파일:     {metrics_path}")
    
    # 성능 요약 출력
    if performance_summary:
        print(f"\n📊 전체 성능 요약:")
        print(f"   • 전체 시간: {performance_summary.get('total_time_sec', 'N/A')}초")
        print(f"   • 모델 로드: {performance_summary.get('model_load_time_sec', 'N/A')}초")
        print(f"   • 평균 추론: {performance_summary.get('avg_inference_time_sec', 'N/A')}초")
        print(f"   • GPU 메모리: {performance_summary.get('initial_gpu_memory_mb', 'N/A')}MB")
        print(f"   • 프로세스 메모리: {performance_summary.get('initial_process_memory_mb', 'N/A')}MB")
        
        # Multi-GPU 정보 출력
        actual_gpu_count = performance_summary.get('actual_gpu_count')
        multi_gpu_requested = performance_summary.get('multi_gpu_requested', False)
        unsloth_support = performance_summary.get('unsloth_multi_gpu_support')
        
        if actual_gpu_count and actual_gpu_count > 1:
            print(f"   • GPU 개수: {actual_gpu_count}개")
            if multi_gpu_requested:
                print("   • Multi-GPU 요청: ✅ 예")
                if unsloth_support is False:
                    print("   • Unsloth 제약: GPU 0만 사용됨")
            else:
                print("   • Multi-GPU 요청: ❌ 아니오")
        
        # GPU별 메모리 상세 정보
        gpu_memory_per_device = performance_summary.get('gpu_memory_per_device', {})
        if gpu_memory_per_device and len(gpu_memory_per_device) > 1:
            print("   • GPU별 메모리 분산:")
            for gpu_name, memory_info in gpu_memory_per_device.items():
                if isinstance(memory_info, dict):
                    actual_idx = memory_info.get('actual_index', 'N/A')
                    virtual_idx = memory_info.get('virtual_index', 'N/A')
                    gpu_device_name = memory_info.get('name', 'Unknown GPU')
                    
                    # nvidia-smi 정보 우선 사용
                    if 'nvidia_used_mb' in memory_info:
                        nvidia_used = memory_info['nvidia_used_mb']
                        nvidia_total = memory_info['nvidia_total_mb']
                        torch_allocated = memory_info.get('torch_allocated_mb', 0)
                        torch_reserved = memory_info.get('torch_reserved_mb', 0)
                        
                        if actual_idx != virtual_idx and actual_idx != 'N/A' and virtual_idx != 'N/A':
                            print(f"     - GPU {actual_idx} (가상 {virtual_idx}): {nvidia_used:.1f}MB / {nvidia_total:.1f}MB - {gpu_device_name}")
                        else:
                            print(f"     - GPU {actual_idx}: {nvidia_used:.1f}MB / {nvidia_total:.1f}MB - {gpu_device_name}")
                        
                        if torch_allocated > 0 or torch_reserved > 0:
                            print(f"       └─ PyTorch: {torch_allocated:.1f}MB 할당, {torch_reserved:.1f}MB 예약")
                    else:
                        # PyTorch 정보만 있는 경우
                        allocated = memory_info.get('allocated_mb', 0)
                        total = memory_info.get('total_mb', 0)
                        reserved = memory_info.get('reserved_mb', 0)
                        
                        if actual_idx != virtual_idx and actual_idx != 'N/A' and virtual_idx != 'N/A':
                            print(f"     - GPU {actual_idx} (가상 {virtual_idx}): {allocated:.1f}MB / {total:.1f}MB - {gpu_device_name} [PyTorch만]")
                        else:
                            print(f"     - GPU {actual_idx}: {allocated:.1f}MB / {total:.1f}MB - {gpu_device_name} [PyTorch만]")
                        
                        if reserved > 0:
                            print(f"       └─ PyTorch 예약: {reserved:.1f}MB")

    print(f"\n🎯 정확도 요약:")
    print(f"   • 완전 일치: {acc_exact:.1%} ({total_exact}/{n})")
    print(f"   • 가운데 한글: {acc_mid:.1%}")
    print(f"   • 지역명: {acc_region:.1%}")
    print(f"   • 숫자: {acc_digit:.1%}")
    print(f"   • 평균 유사도: {mean_sim:.3f}")

if __name__ == "__main__":
    main()
