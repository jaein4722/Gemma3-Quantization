# API guide

# - Swagger UI : http://aict.snuailab.ai:12333/docs
# - Endpoint: /v1/chat/completions

### 클라이언트 호출 예시 (Python)

import requests
import base64

image_path = "./images/crop/easy/0100_20240923000157451_전북32바1924.jpg"
url = "http://localhost:12333/v1/chat/completions"

# 인증키는 vLLM 서버에서는 무시됨 → 아무 값으로 설정
headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer EMPTY"
}

# 이미지 로컬 파일 → base64 Data URL로 변환
with open(image_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

data_url = f"data:image/jpeg;base64,{b64}"

# 요청 payload
payload = {
    "model": "gemma3-vlm-qlora",   # --served-model-name에서 지정한 이름
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "자동차 번호판이 무엇인가요?"},
                {"type": "image_url", "image_url": {"url": data_url}}
            ]
        }
    ],
    "max_tokens": 100,
    "temperature": 0.0
}

# API 호출
resp = requests.post(url, headers=headers, json=payload)
resp.raise_for_status()

result = resp.json()
print(result["choices"][0]["message"]["content"])

### 주의 사항
# - 해당 API는 OpenAI 호환 규격을 따르므로, 이미지는 URL 또는 Base64 Data URL 형식으로만 전달 가능합니다.
# - 파일 업로드(multipart/form-data)는 지원하지 않으며, 필요 시 별도의 FastAPI 게이트웨이를 두어 파일을 Base64로 변환 후 전달하는 방식을 사용하세요.