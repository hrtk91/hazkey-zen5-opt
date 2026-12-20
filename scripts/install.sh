#!/usr/bin/env bash
# Install the personalized hazkey-server into ~/.local (no root needed).
# fcitx5 launches "hazkey-server" via PATH, and ~/.local/bin precedes /usr/bin.
# Uninstall: rm ~/.local/bin/hazkey-server && rm -r ~/.local/lib/hazkey-personal
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/hazkey-server"
LIB="$HOME/.local/lib/hazkey-personal"
DEST="$LIB/hazkey"
PDIR="${XDG_DATA_HOME:-$HOME/.local/share}/hazkey/personalization"

# server
mkdir -p "$DEST/libllama/backends" "$HOME/.local/bin"
SWIFT_OUT="$BUILD/swift-build/x86_64-unknown-linux-gnu/release"
install -m 755 "$SWIFT_OUT/hazkey-server" "$DEST/hazkey-server"
# resource bundles (tokenizer for personalization) are looked up next to the binary
rm -rf "$DEST/"*.resources
cp -rL "$SWIFT_OUT"/*.resources "$DEST/"
install -m 644 "$BUILD"/bin/lib{llama,ggml,ggml-base}.so "$DEST/libllama/"
if [ -f "$BUILD/bin/libggml-cpu.so" ]; then
    install -m 644 "$BUILD/bin/libggml-cpu.so" "$DEST/libllama/"
    rm -f "$DEST/libllama/backends/"libggml-cpu-*.so
else
    install -m 644 "$BUILD"/bin/libggml-cpu-*.so "$DEST/libllama/backends/"
fi

cat > "$HOME/.local/bin/hazkey-server" <<WRAPPER
#!/usr/bin/sh
# personalized hazkey-server wrapper (installed by $ROOT/scripts/install.sh)
export GGML_BACKEND_DIR="$DEST/libllama/backends/"
export LD_LIBRARY_PATH="$DEST/libllama\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
ENV_FILE="\${XDG_CONFIG_HOME:-\$HOME/.config}/hazkey/env"
if [ -f "\$ENV_FILE" ]; then
    . "\$ENV_FILE"
fi
if [ -n "\${HAZKEY_CPU_AFFINITY:-}" ] && command -v taskset >/dev/null 2>&1; then
    set -- taskset -c "\$HAZKEY_CPU_AFFINITY" "$DEST/hazkey-server" "\$@"
else
    set -- "$DEST/hazkey-server" "\$@"
fi
if [ -n "\${HAZKEY_CPU_WEIGHT:-}" ] && command -v systemd-run >/dev/null 2>&1; then
    exec systemd-run --user --scope -q -p "CPUWeight=\$HAZKEY_CPU_WEIGHT" "\$@"
fi
exec "\$@"
WRAPPER
chmod 755 "$HOME/.local/bin/hazkey-server"

# trainer + scripts
LMT="$ROOT/lmtrain/.build/release"
mkdir -p "$LIB/lmtrain" "$LIB/scripts"
install -m 755 "$LMT/lmtrain" "$LIB/lmtrain/lmtrain"
rm -rf "$LIB/lmtrain/"*.resources
cp -rL "$LMT"/*.resources "$LIB/lmtrain/"
install -m 644 "$ROOT"/scripts/{commitlog,train_personal,eval_replay,hazkey_client}.py "$LIB/scripts/"
# the adoption gate in train_personal.py replays commits through an isolated server (needs protobuf)
mkdir -p "$LIB/scripts/pyproto"
install -m 644 "$ROOT"/build/pyproto/*_pb2.py "$LIB/scripts/pyproto/"
if [ ! -x "$LIB/venv/bin/python" ]; then
    uv venv -q "$LIB/venv"
fi
uv pip install -q --python "$LIB/venv/bin/python" protobuf

# nightly training timer
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
install -m 644 "$ROOT"/systemd/hazkey-personal-train.{service,timer} "$UNIT_DIR/"
systemctl --user daemon-reload

# personalization data
mkdir -p "$PDIR"
touch "$PDIR/commit_log.enabled"
if [ ! -e "$PDIR/base/lm_c_abc.marisa" ]; then
    mkdir -p "$PDIR/base"
    cp "$ROOT"/data/lm/base/lm_*.marisa "$PDIR/base/"
fi

echo "installed. restart server: kill \$(pgrep -x hazkey-server) (fcitx5 relaunches it)"
