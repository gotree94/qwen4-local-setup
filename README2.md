# Qwen4 로컬 실행 환경 점검 및 설정 가이드

- 작성일: 2026-12-09
- 대상 머신: `gotree94-ROG-Strix-SCAR-16-G635LX-G635LX` (Ubuntu 22.04, kernel 6.8.0-138-generic)
- 목적: 현재 노트북에서 Qwen4 실행 가능 여부 검토 결과와 실제 실행을 위한 환경 설정 절차 정리

## 1. 현재 시스템 사양 (점검 결과)

| 항목 | 값 | Qwen4 실행 관점 |
|---|---|---|
| CPU | Intel(R) Core(TM) Ultra 9 275HX (24 cores) | CPU 오프로딩/전처리 충분 |
| RAM | 62GiB (가용 ~56GiB), Swap 29GiB | **GGUF 양자화 모델 CPU+GPU 혼합 구동에 핵심 자원** |
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24,463 MiB VRAM | 24GB VRAM: 소형/양자화 모델 GPU 구동에 적합, 대형 FP16 풀로딩은 부족 |
| NVIDIA Driver / CUDA | Driver 580.159.04 / CUDA 13.0 | 최신 드라이버, CUDA 사용 가능 |
| 디스크 여유 | `/` 2.4T 여유 (3.6T 중 1.1T 사용) | 모델 다운로드/캐시 충분 |
| Python / PyTorch | Python 3.x, `torch 2.11.0+cu130`, CUDA available=True | PyTorch 기반 추론 가능 |
| Ollama | `ollama 0.40.15` 설치됨 (`/usr/local/bin/ollama`) | 로컬 GGUF 실행 경로로 사용 가능 |
| vLLM | 설치됨 (`~/.local/bin/vllm`) | 고성능 서빙용, 단 24GB VRAM 제약 고려 필요 |
| Docker | 설치됨 (`/usr/bin/docker`) | 컨테이너 실행 옵션 가능 |
| llama.cpp (llama-server/llama-cli) | **미설치 확인** | GGUF 직접 실행 시 설치 권장 |

## 2. Qwen4 모델 구분 (중요)

"Qwen4"는 단일 모델이 아니라 계열입니다. 로컬 실행 가능 여부가 모델별로 다릅니다.

| 모델 | 상태/형태 | 주요 스펙(공개 정보 기준) | 이 머신 로컬 실행 |
|---|---|---|---|
| **Qwen4-Max** | Alibaba Cloud / QwenCloud API 중심 (폐쇄형 서비스 모델) | 2.4T total params, 71B activated/token, MoE, 네이티브 비전, 1M context | **불가 (로컬 가중치 미공개/API 사용)** |
| **Qwen4-35B-A3B** | 오픈웨이트 (Hugging Face/ModelScope 공개) | MoE, ~35B 메인 + ~20.5B PLE(총 ~56B), 활성 ~3.8B/token, 256 routed experts, 텍스트/이미지/비디오 입력, 1M context, Apache-2.0 | **가능 (양자화 + GPU/CPU 오프로딩 권장)** |

> 결론: **"Qwen4를 로컬에서" 실행하려면 현실적으로 `Qwen4-35B-A3B`(오픈웨이트) 대상**입니다. `Qwen4-Max`는 API로만 사용합니다.

## 3. 실행 가능성 판단 (이 머신 기준)

### 3.1 메모리/VRAM 추정

- BF16 가중치만 대략 100GB+ 수준(56B 규모) → 24GB VRAM 단독 로딩 불가, 62GB RAM에도 빡빡/실용성 낮음.
- FP8도 단일 24GB VRAM에 풀로딩 어려움.
- **GGUF 양자화(Q4_K_M/Q5_K_M 등)** 시 가중치가 대략 30~40GB대(모델/포맷에 따라 변동)로 감소:
  - 62GB RAM에 모델 상주 가능.
  - 24GB VRAM에 일부 레이어를 오프로딩하여 속도 향상 가능.
  - **이 머신의 가장 현실적인 로컬 실행 방식**.

### 3.2 권장 실행 방식 우선순위

1. **llama.cpp (`llama-server`/`llama-cli`) + GGUF 양자화** — 24GB VRAM + 62GB RAM 혼합 추론에 가장 적합. (권장)
2. **Ollama + GGUF(수동 import)** — 사용 편의성 좋음. 단, Qwen4 아키텍처(Gated DeltaNet/QSA/PLE 등) 지원을 위해 **최신 Ollama/llama.cpp 엔진**이 필요할 수 있음.
3. **vLLM** — 동시성/서빙 성능 우수하나, 24GB VRAM 제약으로 35B급 MoE 풀서빙은 설정 제약 큼(AWQ/GPTQ/FP8 등 지원 포맷 및 vLLM의 Qwen4 지원 버전 확인 필요).
4. **Transformers + device_map(offload)** — 호환성 확인용으로 가능하나 느림.

## 4. 사전 준비

### 4.1 공통 확인 명령

```bash
# GPU/드라이버
nvidia-smi

# CUDA/PyTorch
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 디스크/메모리
free -h
df -h /
```

### 4.2 모델/캐시 디렉터리 준비 (권장)

```bash
mkdir -p ~/models/qwen4
mkdir -p ~/models/gguf
# Hugging Face 캐시를 넉넉한 디스크로 두고 싶으면:
# export HF_HOME=~/models/hf-cache
```

### 4.3 Hugging Face CLI (모델 다운로드용)

```bash
python3 -m pip install -U "huggingface_hub[cli]"
# 필요 시 로그인(게이트된 모델이 아닌 경우 보통 불필요)
# huggingface-cli login
```

## 5. 방법 A — llama.cpp로 GGUF 실행 (권장)

Qwen4-35B-A3B는 최신 아키텍처이므로 **최신 llama.cpp 빌드**가 필요합니다.

### 5.1 llama.cpp 설치 (빌드)

```bash
# 의존성
sudo apt-get update
sudo apt-get install -y build-essential cmake git libcurl4-openssl-dev

# 소스 받기
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# CUDA 빌드 (RTX 5090)
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 바이너리 확인
./build/bin/llama-cli --version
./build/bin/llama-server --version
```

> 참고: 시스템 CUDA 툴킷이 없으면 `nvidia-cuda-toolkit` 설치 또는 CUDA toolkit 경로 설정이 필요할 수 있습니다. 드라이버/CUDA 런타임은 이미 확인됨.

### 5.2 GGUF 모델 다운로드

Hugging Face에서 `Qwen4-35B-A3B`의 GGUF 양자화본을 확인해 다운로드합니다. (Qwen4는 2026-12-04 공개된 최신 모델이므로, 공식/커뮤니티 GGUF 저장소명은 시점에 따라 달라질 수 있음)

```bash
# 예시: 저장소/파일명은 실제 공개된 GGUF 리포지토리로 교체
# huggingface-cli download <GGUF_REPO> <FILENAME>.gguf --local-dir ~/models/gguf/qwen4-35b-a3b

# 저장소 내 파일 목록 확인 예시
# huggingface-cli ls <GGUF_REPO>
```

선택 가이드(24GB VRAM + 62GB RAM):
- `Q4_K_M`: 품질/메모리 균형 (1차 추천)
- `Q5_K_M`: 품질 우선, 메모리 더 사용
- `Q3_K_M`/`IQ*`: 메모리 부족 시 대안

### 5.3 실행 (GPU 오프로딩)

```bash
cd ~/llama.cpp
# -ngl: GPU로 올릴 레이어 수 (24GB에서 크게 잡고 OOM 시 줄임)
# -c: 컨텍스트 길이 (메모리에 따라 조절, 처음엔 8192~32768로 시작)
./build/bin/llama-cli \
  -m ~/models/gguf/qwen4-35b-a3b/<MODEL_FILE>.gguf \
  -ngl 99 \
  -c 8192 \
  -t 12 \
  --temp 0.7 \
  -p "안녕하세요. 자기소개를 해주세요."
```

서버 모드(OpenAI 호환 API):

```bash
./build/bin/llama-server \
  -m ~/models/gguf/qwen4-35b-a3b/<MODEL_FILE>.gguf \
  -ngl 99 \
  -c 8192 \
  --host 127.0.0.1 --port 8080
```

```bash
# 호출 테스트
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"hello"}]}'
```

튜닝 포인트:
- OOM/느릴 때: `-ngl` 낮추기(예: 60→40), `-c` 줄이기, 더 작은 양자화 선택.
- 속도 개선: `-fa`(flash attention) 지원 빌드/옵션 확인, KV 캐시 양자화(`-ctk q4_0 -ctv q4_0`) 검토.

## 6. 방법 B — Ollama로 실행

### 6.1 Ollama 버전/지원 확인

```bash
ollama --version
# Qwen4는 최신 아키텍처이므로 Ollama 엔진이 Qwen4를 지원하는 버전이어야 함.
# 필요 시 업데이트:
curl -fsSL https://ollama.com/install.sh | sh
```

### 6.2 (가능한 경우) 공식 태그 실행

```bash
# Ollama 라이브러리에 qwen4 태그가 올라온 경우에만 동작
ollama pull qwen4:35b-a3b
ollama run qwen4:35b-a3b
```

### 6.3 (태그 없을 때) GGUF 수동 Import

```bash
# 1) GGUF 다운로드 후 Modelfile 작성
cat > ~/models/gguf/qwen4-35b-a3b/Modelfile <<'EOF'
FROM ./<MODEL_FILE>.gguf
PARAMETER temperature 0.7
PARAMETER num_ctx 8192
EOF

# 2) 모델 생성
cd ~/models/gguf/qwen4-35b-a3b
ollama create qwen4-35b-a3b -f Modelfile

# 3) 실행
ollama run qwen4-35b-a3b
```

확인:
```bash
ollama list
ollama ps
```

> 주의: Ollama가 Qwen4 아키텍처를 아직 지원하지 않으면 import/실행이 실패할 수 있습니다. 그 경우 방법 A(llama.cpp 최신 빌드)를 사용하세요.

## 7. 방법 C — vLLM (제약 있음, 참고)

vLLM은 이미 설치되어 있으나(`~/.local/bin/vllm`), 이 머신의 24GB VRAM에서 Qwen4-35B-A3B를 그대로 서빙하기는 어렵습니다.

```bash
# 설치/버전 확인
vllm --version
python3 -c "import vllm; print(vllm.__version__)"
```

시도해볼 수 있는 조건:
- vLLM이 Qwen4-35B-A3B 아키텍처를 지원하는 최신 버전일 것.
- FP8/AWQ/GPTQ 등 VRAM에 맞는 양자화 포맷이 제공되고 vLLM이 해당 포맷을 지원할 것.
- `--gpu-memory-utilization`, `--max-model-len`, `--kv-cache-dtype` 등으로 메모리 조절.

예시(지원되는 경우에만, 파라미터는 실제 모델/버전에 맞게 조정):
```bash
vllm serve Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192
```

24GB VRAM에서 실패하면: GGUF+llama.cpp(방법 A)로 전환.

## 8. 방법 D — Transformers (호환성 확인/저속)

```bash
python3 -m pip install -U transformers accelerate safetensors pillow
```

```python
# quick_check.py (개념 예시) — VRAM 24GB 한계로 CPU offload 필요, 매우 느릴 수 있음
from transformers import AutoProcessor, AutoModelForCausalLM
import torch

model_id = "Qwen/Qwen4-35B-A3B"  # 실제 공개 ID 확인 필요
# device_map="auto" + offload는 가능하나 느리고 메모리 압박 큼
```

> 56B급 모델을 24GB GPU + 62GB RAM에서 transformers로 돌리면 가능하더라도 속도가 매우 느릴 수 있습니다. 실사용 목적이면 GGUF 경로 권장.

## 9. Qwen4-Max를 "사용"해야 하는 경우 (로컬 아님)

Qwen4-Max는 로컬 가중치 실행 대상이 아니므로 API로 사용합니다.

- QwenCloud / Alibaba Cloud Model Studio의 `qwen4-max` API 사용
- OpenAI 호환 또는 Anthropic 호환 엔드포인트(플랫폼 제공 방식 확인)
- 기존 코드/에이전트는 API base URL + 키만 설정하면 전환 가능

(주의: API 키는 코드/문서/깃에 평문으로 저장하지 말 것. 환경변수/비밀관리 도구 사용.)

## 10. 빠른 시작 체크리스트 (권장 순서)

- [ ] `nvidia-smi`로 GPU 유휴 VRAM 확인 (현재 약 23GB 가용)
- [ ] `python3 -m pip install -U huggingface_hub[cli]`
- [ ] `~/llama.cpp` 최신 소스 CUDA 빌드
- [ ] Hugging Face에서 `Qwen4-35B-A3B` GGUF(Q4_K_M) 파일 확인/다운로드
- [ ] `llama-cli -ngl 99 -c 8192`로 첫 응답 확인
- [ ] OOM 시 `-ngl`/`-c` 하향 또는 더 작은 양자화 선택
- [ ] 안정화 후 `llama-server`로 로컬 API 띄우기

## 11. 트러블슈팅

| 증상 | 원인 가능성 | 대응 |
|---|---|---|
| `CUDA out of memory` | GPU 레이어 과다 / 컨텍스트 과다 / KV 캐시 큼 | `-ngl` 감소, `-c` 감소, KV cache 양자화, 더 작은 GGUF 사용 |
| 모델 로드 자체 실패(unknown architecture/tensor) | llama.cpp/Ollama가 Qwen4 아키텍처 미지원 | llama.cpp를 최신 main으로 업데이트 후 재빌드, Ollama 업데이트 |
| 로딩은 되지만 매우 느림 | 대부분 CPU에서 실행 중 | `-ngl` 상향, GPU 오프로딩 확인, Q4 양자화 사용, 불필요한 컨텍스트 축소 |
| 응답 품질 저하 | 과도한 저비트 양자화 | Q4_K_M → Q5_K_M/Q6_K 상향 |
| 디스크 부족 | 큰 모델/캐시 누적 | `~/models` 정리, HF 캐시 위치 확인(`HF_HOME`) |
| vLLM 실행 OOM/미지원 | VRAM 부족 또는 Qwen4 지원 미성숙 | GGUF+llama.cpp로 전환 |

## 12. 이 머신에 대한 최종 권고

- **지금 당장 로컬 실행 대상:** `Qwen4-35B-A3B` (오픈웨이트) — **가능**.
- **추천 구성:** `llama.cpp (CUDA 빌드) + GGUF Q4_K_M + GPU 오프로딩(-ngl) + 초기 컨텍스트 8k`.
- **비추천/불가:** `Qwen4-Max` 로컬 실행(비공개/API 전용).
- **기대 성능 감각:** 활성 파라미터가 ~3.8B로 작아 MoE 특성상 디코딩은 비교적 가벼울 수 있으나, 총 가중치(~56B) 로딩/메모리 대역폭과 PLE 구조에 따라 초기 로딩·메모리 사용량이 큼. 24GB VRAM + 62GB RAM 조합은 "실행 가능" 범위에 해당.

## 13. 참고 링크 (공식/확인용)

- Qwen4-Max 발표: https://www.alibabagroup.com/en-US/document-2060139246777270272
- Qwen4-35B-A3B HF 블로그: https://huggingface.co/blog/qwen4
- Qwen4 GitHub: https://github.com/QwenLM/qwen4
- Qwen4-Max GitHub: https://github.com/AlibabaCloud-Official/Qwen4
- Alibaba Cloud Model Studio 릴리스 노트: https://www.alibabacloud.com/help/en/model-studio/newly-released-models
- llama.cpp: https://github.com/ggml-org/llama.cpp
- Ollama: https://ollama.com

## 14. 실제 진행 기록 (이 머신)

### 14.1 Ollama로 Qwen4-35B-A3B 설치/실행 (완료)

- 사용 엔진: `ollama 0.40.15` (`/usr/local/bin/ollama`, systemd 서비스)
- 모델 저장소: `/usr/share/ollama/.ollama/models` (기본값, `OLLAMA_MODELS` 미설정)

실행한 명령:

```bash
ollama pull qwen4:35b-a3b
ollama run qwen4:35b-a3b
```

확인된 실제 구성요소(ollama registry manifest 기준):
- `qwen4-35b-a3b-q4_K_M.gguf` (model, 약 36 GB) — `sha256:daea797ee6a0...`
- `mmproj-qwen4-35b-a3b-bf16.gguf` (vision projector, 약 902 MB) — `sha256:fa3362663e3f...`
- license/params 레이어 포함

상태 확인:
```bash
ollama list
ollama ps
# 대화 종료: /bye
```

### 14.2 pull 중 발생한 이슈와 해결

증상:
```text
Error: remove /usr/share/ollama/.ollama/models/blobs/sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5-partial-0: no such file or directory
```

원인:
- 이전 pull 중단으로 `...-partial` / `...-partial-17` 찌꺼기가 남았고, 서버가 기대하는 `...-partial-0`이 없어 정리 단계에서 실패.
- 모델 저장소가 `/usr/share/ollama/.ollama/models`(`ollama:ollama`, 755) 소유라 일반 사용자 권한으로 partial 삭제 불가.

해결(사용한 절차):
```bash
sudo systemctl stop ollama
sudo rm -f /usr/share/ollama/.ollama/models/blobs/sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5-partial*
sudo systemctl start ollama
ollama pull qwen4:35b-a3b
```

참고(무관 경고): 쉘 시작 시 `bash: .../ros_ws/install/setup.bash: No such file or directory`가 보일 수 있으나 ollama와 무관(없는 ROS setup.bash를 source하는 설정 문제).

## 15. 웹 UI로 사용하기 (Open WebUI)

Ollama가 `127.0.0.1:11434`에서 동작 중일 때 Open WebUI를 붙여 브라우저로 사용 가능.

```bash
docker run -d --name open-webui --network=host \
  -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  -v open-webui:/app/backend/data --restart unless-stopped \
  ghcr.io/open-webui/open-webui:main
```

- 접속: `http://localhost:8080`
- 모델 선택: 채팅 화면 상단 `Select a model` 드롭다운에서 `qwen4:35b-a3b` 선택
- 모델이 안 보이면: 새로고침(F5) 또는 `Settings > Connections`에서 Ollama URL이 `http://127.0.0.1:11434`인지 확인
- 중지/삭제: `docker rm -f open-webui`

## 16. 로컬 디렉토리 파일 생성/수정/번역 작업에 쓰는 방법

모델(Ollama)은 텍스트 생성만 수행하고 파일시스템을 직접 수정하지 못함. 파일 작업이 필요하면 아래처럼 **도구(에이전트/스크립트)**가 파일을 읽고/쓰고, 모델은 내용을 생성하도록 연결해야 함.

### 16.1 Aider (추천: 로컬 파일 생성/수정/번역)

```bash
python3 -m pip install -U aider-chat
cd /작업할/디렉토리
OLLAMA_API_BASE=http://127.0.0.1:11434 aider --model ollama_chat/qwen4:35b-a3b
```

사용 예:
- `이 폴더의 report.md를 영어로 번역해 report_en.md로 만들어줘`
- `/add 대상파일` 후 수정 요청 (git diff로 변경 확인/적용)
- git 저장소에서 사용하면 변경 추적이 가장 편함

### 16.2 Open WebUI (참조/문서 기반 작업)

- 채팅/문서 업로드 기반 번역·요약에는 편리.
- 호스트 디렉토리를 직접 편집하는 에이전트 용도는 제한적이므로, 로컬 폴더를 마운트해 참조용으로 쓸 수 있음:

```bash
docker rm -f open-webui
docker run -d --name open-webui --network=host \
  -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  -v open-webui:/app/backend/data \
  -v /home/gotree94/작업폴더:/app/backend/data/docs-local \
  --restart unless-stopped ghcr.io/open-webui/open-webui:main
```

### 16.3 Python 스크립트 (일괄 번역/자동 생성)

Ollama 로컬 API(`http://127.0.0.1:11434/api/chat`)로 요청을 보내고 결과를 파일로 저장하는 방식. 배치 번역/문서 생성 자동화에 적합.

```bash
# API 동작 확인 예시
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen4:35b-a3b",
  "messages": [{"role":"user","content":"hello"}],
  "stream": false
}'
```

### 16.4 선택 가이드

| 목적 | 추천 |
|---|---|
| 터미널에서 로컬 파일 직접 수정/생성/번역 | Aider |
| 브라우저 채팅/문서 업로드 Q&A | Open WebUI |
| 반복/대량 파일 일괄 처리 | Python 스크립트 + Ollama API |
