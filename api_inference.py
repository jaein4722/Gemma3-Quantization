import argparse, json, csv, pathlib, tqdm
from PIL import Image
import base64
import io
import os
import warnings
from unicodedata import normalize
import requests
from knockknock import discord_sender

# 모든 경고 메시지 억제
warnings.filterwarnings("ignore")

def collect_images(root):
    exts = {".jpg",".jpeg",".png",".bmp",".gif",".tif",".tiff"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)

def plate_from_name(fn:str):
    return pathlib.Path(fn).stem.split("_")[-1]

def encode_image_to_base64(image_path):
    """이미지를 base64로 인코딩"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

@discord_sender(webhook_url="https://discord.com/api/webhooks/1397135586187415563/5ceEVxHFL4SJWzGOJephRA-ouONo4uVIfJok-2417x_PZ_9SAfPleeHN_Ank2_G6Ap44")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q","--question",required=True,
                    help="{번호} 자리 치환용 질문 템플릿")
    ap.add_argument("--data_path",default="..")
    ap.add_argument("--img_dir", default="images")
    ap.add_argument("--out_dir", default="../outputs/gpt")
    ap.add_argument("--batch",type=int,default=1, help="배치 크기 (현재 API 특성상 1만 지원)")
    ap.add_argument("--model", default="gemma3-vlm-qlora",
                    help="사용할 모델 이름 (--served-model-name 과 일치)")
    ap.add_argument("--max_tokens", type=int, default=100, help="최대 토큰 수")
    ap.add_argument("--temperature", type=float, default=0.0, help="Temperature (0.0-2.0)")
    ap.add_argument("--api_url", default="http://localhost:12333/v1/chat/completions")
    ap.add_argument("--use_system", action="store_true", help="System 메시지 사용 여부")
    args = ap.parse_args()

    root   = pathlib.Path(args.data_path).expanduser().resolve()
    imgdir = (root/args.img_dir).resolve()
    outdir = (root/args.out_dir).resolve(); outdir.mkdir(parents=True,exist_ok=True)
    out_json, out_csv = outdir/"results.json", outdir/"results.csv"

    print(f"▣ 모델: {args.model}")
    print(f"▣ 온도: {args.temperature}, 최대 토큰: {args.max_tokens}")
    print(f"▣ API URL: {args.api_url}")

    imgs = collect_images(imgdir)
    if not imgs:
        raise RuntimeError(f"이미지 없음: {imgdir}")
    print(f"▣ {len(imgs)}개 이미지 발견")

    # 공통 헤더 (vLLM 서버는 Authorization 무시 → 임의 값)
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer EMPTY"
    }

    results = []
    # ───────────────── CSV를 미리 열어두고 실시간 기록 ────────────────
    with out_csv.open("w", newline="", encoding="utf-8") as f_csv:
        wr = csv.writer(f_csv)
        wr.writerow(["image", "answer"])              # 헤더

        for i in tqdm.trange(0, len(imgs), args.batch, desc="번호판 추론"):
            batch_paths = imgs[i:i+args.batch]
            
            # 현재 API 특성상 배치=1로 처리
            for path in batch_paths:
                # data_path 기준 상대경로 (images 하위 폴더 구조 포함)
                rel_image = str(path.relative_to(imgdir))
                try:
                    # 이미지를 base64로 인코딩 → Data URL
                    base64_image = encode_image_to_base64(path)
                    data_url = f"data:image/jpeg;base64,{base64_image}"

                    # 질문 생성
                    q = args.question.replace("{번호}", plate_from_name(path.name))

                    # HTTP POST 페이로드 구성
                    # 메시지 구성 (system 프롬프트 사용 여부에 따라)
                    messages = []
                    if args.use_system:
                        messages.append({
                            "role": "system",
                            "content": [
                                {"type": "text", "text": "You are an expert OCR assistant that can read and interpret text from images accurately."}
                            ]
                        })
                    
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": q},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url}
                            }
                        ]
                    })

                    payload = {
                        "model": args.model,
                        "messages": messages,
                        "max_tokens": args.max_tokens,
                        "temperature": args.temperature
                    }

                    resp = requests.post(args.api_url, headers=headers, json=payload, timeout=120)
                    resp.raise_for_status()
                    result = resp.json()

                    # 응답 추출 (OpenAI 호환 스키마)
                    answer = result["choices"][0]["message"]["content"]

                    # 결과 후처리 (기존 로직과 동일)
                    ans = normalize("NFKC", answer).replace("\u200b", "").strip()
                    
                    wr.writerow([rel_image, ans])   # ▼ CSV 실시간 기록
                    f_csv.flush()                   #   └─ 즉시 디스크 반영
                    results.append({"image": rel_image, "answer": ans})
                    
                except Exception as e:
                    print(f"❌ {path.name} 처리 중 오류: {e}")
                    # 오류 발생 시에도 결과 기록 (빈 답변 대신 오류 메시지)
                    error_msg = f"ERROR: {str(e)}"
                    wr.writerow([rel_image, error_msg])
                    f_csv.flush()
                    results.append({"image": rel_image, "answer": error_msg})
                    continue

    # ───────────────── JSON 저장 (종료 시점 한꺼번에) ────────────────
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n✓ 완료: {len(results)}개 결과를 {outdir} 에 저장했습니다.")

if __name__ == "__main__":
    main()
