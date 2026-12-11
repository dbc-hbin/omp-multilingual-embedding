# OMP Harrier Embeddings

[Microsoft Harrier-OSS v1 0.6B](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)로 OMP 메모리를 검색하는 로컬 임베딩 서버입니다. 공식 BF16 가중치를 그대로 쓰며, Apple Silicon macOS에서는 **MLX/Metal**, Linux에서는 NVIDIA GPU의 **PyTorch/CUDA** 또는 AMD Ryzen APU의 **PyTorch/ROCm**으로 실행합니다. 메모리 원문과 검색어는 로컬 서버에서 처리합니다.

## 모델 다운로드

모델 가중치는 이 레포에 포함하지 않습니다. 첫 실행 시 서버가 공식 가중치와 토크나이저를 다운로드합니다. 직접 받으려면 [모델 파일 전체 보기](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/tree/main) 또는 [BF16 가중치 다운로드](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/resolve/main/model.safetensors?download=true)를 이용하세요. 수동 다운로드 시 가중치 외에 모델 설정과 토크나이저 파일도 필요합니다.

## 설치 및 수동 실행

[uv](https://docs.astral.sh/uv/getting-started/installation/)와 Python 3.12를 사용합니다.

**macOS — Apple Silicon**: 레포를 클론한 디렉터리에서 실행합니다.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
./start.sh
```

Linux에서는 레포를 클론한 디렉터리에서 아래 명령을 실행합니다. `systemd` 자동 시작을 쓸 경우 레포를 `$HOME/.local/share/omp-harrier-embeddings`에 클론하세요.

**Linux — NVIDIA CUDA**: 네이티브 BF16을 지원하는 GPU(Ampere 이상)와 CUDA 12.8을 지원하는 NVIDIA 드라이버가 필요합니다. 아래는 Linux x86-64용 설치 방법입니다.

```sh
uv venv --python 3.12
uv pip install --torch-backend=cu128 -r requirements.txt
./start.sh
```

**Linux — AMD Ryzen APU (ROCm)**: Linux x86-64, Python 3.12, [AMD ROCm 7.2.1 지원표](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html)에 포함된 `gfx1150` 또는 `gfx1151` APU가 필요합니다. 먼저 AMD 가이드에 따라 [Ryzen용 Linux 드라이버와 ROCm](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installryz/native_linux/install-ryzen.html)을 준비하세요.

```sh
uv venv --python 3.12
uv pip install -r requirements-rocm.txt
./start.sh
```

`requirements-rocm.txt`는 AMD가 제공하는 ROCm 7.2.1용 PyTorch 2.9.1을 설치합니다. CUDA용 의존성과 같은 가상환경에 섞지 마세요. 서버는 설치된 PyTorch 빌드에 맞춰 GPU를 사용하므로 별도 백엔드 옵션은 필요 없습니다.

서버는 `127.0.0.1:8318`에만 바인딩합니다. 첫 실행은 Hugging Face에서 모델을 다운로드합니다. 자동 시작을 설정하기 전에 한 번 수동으로 실행해 다운로드가 끝나고 서버가 뜨는지 확인한 다음 `Ctrl+C`로 종료하세요.

## OMP가 켜질 때 자동 시작

`omp-embeddings-autostart.ts`는 OMP의 `session_start`에서 로컬 서버에 워밍업 요청을 보냅니다. 서버가 꺼져 있으면 아래에 등록한 소켓을 통해 `launchd` 또는 `systemd`가 서버를 켭니다. 이미 실행 중이면 기존 프로세스를 사용합니다.

레포 루트에서 훅을 설치합니다. 예전 `omp-mlx-autostart.ts`를 설치했다면 두 훅을 동시에 두지 마세요. 기존 서비스가 8318번 포트를 사용 중이라면 새 소켓을 등록하기 전에 종료하세요.

```sh
agent_dir="$(omp config path)"
mkdir -p "$agent_dir/extensions"
cp omp-embeddings-autostart.ts "$agent_dir/extensions/"
```

### macOS: launchd

레포 루트에서 LaunchAgent 템플릿을 복사하고 현재 경로를 넣습니다.

```sh
repo="$(pwd -P)"
plist="$HOME/Library/LaunchAgents/io.omp.harrier-embeddings.plist"
mkdir -p "$(dirname "$plist")"
cp io.omp.harrier-embeddings.plist "$plist"
plutil -replace ProgramArguments.0 -string "$repo/.venv/bin/python" "$plist"
plutil -replace ProgramArguments.1 -string "$repo/launchd.py" "$plist"
plutil -replace WorkingDirectory -string "$repo" "$plist"
plutil -replace StandardOutPath -string "$repo/launchd.log" "$plist"
plutil -replace StandardErrorPath -string "$repo/launchd.log" "$plist"
launchctl bootstrap "gui/$(id -u)" "$plist"
```

이미 운영 중인 8318 서버를 Q8로 바꾸려면 [Q8 준비·전환·복구 방법](Q8.md)을 따르세요. 모델 ID와 소켓은 바꾸지 않습니다.

### Linux: systemd 사용자 소켓

수동 실행을 종료한 뒤, `$HOME/.local/share/omp-harrier-embeddings`에서 실행합니다. `.service`가 아니라 `.socket`을 활성화하면 첫 요청까지 GPU를 점유하지 않습니다.

```sh
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$units"
cp omp-harrier-embeddings.socket omp-harrier-embeddings.service "$units/"
systemctl --user daemon-reload
systemctl --user enable --now omp-harrier-embeddings.socket
```

## OMP 메모리 설정

`$(omp config path)/config.yml`의 기존 항목에 다음 설정을 병합하고 OMP를 다시 여세요. 이전 설정에 `mnemopi.embeddingQueryPrefix`가 있다면 삭제하세요. 검색어를 접두사 없이 그대로 임베딩합니다.

```yaml
memory:
  backend: mnemopi
mnemopi:
  embeddingModel: microsoft/harrier-oss-v1-0.6b
  embeddingApiUrl: http://127.0.0.1:8318/v1
```

다른 모델에서 전환할 때는 먼저 메모리 DB를 백업하세요. 모델 변경을 감지하면 Mnemopi가 해당 메모리 은행을 쓰기 모드로 열 때 벡터를 다시 생성합니다.

## 확인

```sh
curl -fsS http://127.0.0.1:8318/v1/models
.venv/bin/python verify.py
```

`verify.py`는 백엔드와 관계없이 1,024차원 정규화 벡터, 배치 처리, 한국어에서 영어 문서 검색을 확인합니다. macOS에서 LaunchAgent와 훅을 설치했다면 `.venv/bin/python verify_autostart.py`로 소켓이 꺼져 있던 서버를 켜는지도 확인할 수 있습니다. 이 명령은 해당 LaunchAgent를 한 번 재등록합니다.

API는 `/v1/models`와 `/v1/embeddings`를 제공합니다. 요청 하나에 최대 64개 입력을 받고 각 입력은 최대 32,768토큰까지 처리합니다(초과분은 잘립니다). 512토큰 이하는 한 GPU 배치로 묶고, 512토큰을 넘는 입력은 각각 따로 처리한 뒤 요청 순서대로 반환합니다. `usage`는 패딩을 제외한 실제 처리 토큰 수입니다. 시작 오류는 macOS의 `launchd.log`, Linux의 `journalctl --user -u omp-harrier-embeddings.service`에서 확인할 수 있습니다.
