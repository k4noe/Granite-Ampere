#!/usr/bin/env bash
# Granite-Ampere build script (Linux x64 / WSL, GCC 13+ or Clang, CUDA 13, CMake 3.24+, Ninja)
# Usage: ./build.sh [cuda_arch] [models]
#   ./build.sh             -> sm_86, all models
#   ./build.sh 86 all      -> same
#   ./build.sh 86 qwen4exp -> one model family
#   ./build.sh 86 "qwen4exp;gemma4;inkling2" -> selected model families
# The TUI (tui/granite_basalt_tui.py) is stdlib Python and is copied to bin/tui automatically.
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${1:-86}"
MODELS="${2:-all}"
JOBS="${BASALT_JOBS:-$(nproc 2>/dev/null || echo 4)}"

for tool in cmake ninja nvcc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "[build] error: $tool was not found on PATH." >&2
    case "$tool" in
      cmake) echo "        Install CMake 3.24 or newer." >&2 ;;
      ninja) echo "        Install Ninja (e.g. apt install ninja-build)." >&2 ;;
      nvcc)  echo "        Install CUDA 13 and add its bin directory to PATH." >&2 ;;
    esac
    exit 1
  fi
done

echo "[build] configuring Granite-Ampere: CUDA arch sm_${ARCH}, models=${MODELS}"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DBASALT_MODELS="${MODELS}" \
  -DBUILD_TESTING=OFF

echo "[build] building with ${JOBS} jobs..."
cmake --build build -j "${JOBS}"

if [[ -f tui/granite_basalt_tui.py ]]; then
  mkdir -p bin/tui
  cp -f tui/granite_basalt_tui.py bin/tui/granite_basalt_tui.py
  echo "[build] TUI bundled: bin/tui/granite_basalt_tui.py"
fi

echo "[build] done. Binaries:"
ls -1 bin/basalt bin/basalt-bench bin/basalt-probe bin/basalt-vision 2>/dev/null || ls -1 bin/
echo "[build] serve with: bin/basalt serve --model MODEL.basalt --kv int8 --max-context 32768"
echo "[build] terminal UI with: bin/basalt --ui"
