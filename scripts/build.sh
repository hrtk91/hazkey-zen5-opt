#!/usr/bin/env bash
# Build hazkey-server (personalized) and lmtrain inside the ime-build podman image.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIBDIR="$HOME/.local/lib/hazkey-personal"

podman build -q -t ime-build "$ROOT/container" >/dev/null
ZENZ_CTX_REL="Sources/KanaKanjiConverterModule/ConversionAlgorithms/Zenzai/Zenz/ZenzContext.swift"
ZENZ_MOUNT=()
if [ -f "$ROOT/hiira-converter/$ZENZ_CTX_REL" ] && [ -f "$ROOT/build/hazkey-server/swift-build/checkouts/AzooKeyKanaKanjiConverter/$ZENZ_CTX_REL" ]; then
    ZENZ_MOUNT=(-v "$ROOT/hiira-converter/$ZENZ_CTX_REL:/work/build/hazkey-server/swift-build/checkouts/AzooKeyKanaKanjiConverter/$ZENZ_CTX_REL:ro,Z")
fi
podman run --rm -v "$ROOT":/work:Z "${ZENZ_MOUNT[@]}" -w /work/fcitx5-hazkey/hazkey-server ime-build bash -c "
set -e
cmake -S . -B /work/build/hazkey-server -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DGGML_VULKAN=OFF \
    -DGGML_NATIVE=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_OPENMP=ON \
    -DHAZKEY_SERVER_SYSTEM_RESOURCE_PATH=/usr/share \
    -DHAZKEY_SERVER_SYSTEM_LIBRARY_PATH=$LIBDIR > /work/build/configure.log
ninja -C /work/build/hazkey-server > /work/build/hazkey-server.log
cd /work/lmtrain && swift build -c release --static-swift-stdlib -Xlinker -L/usr/lib/swift/linux > /work/build/lmtrain.log
"
echo "built: build/hazkey-server, lmtrain/.build/release/lmtrain"
