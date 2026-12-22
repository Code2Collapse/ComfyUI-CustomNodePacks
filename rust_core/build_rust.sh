#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${1:-$(which python3)}"
echo "[c2c_rust_core] Building 32-bit float parallel Rust core for: $PY"
cd "$SCRIPT_DIR"
# L9.607 X16: --locked = the crate versions in Cargo.lock (reproducible builds). Cross-platform helper: build_rust.py
"$PY" -m maturin build --release --locked -i "$PY" --out "$SCRIPT_DIR/dist"
WHEEL=$(ls -t "$SCRIPT_DIR/dist"/c2c_rust_core-*.whl | head -n 1)
"$PY" -m pip install --force-reinstall --no-deps "$WHEEL"
echo "[c2c_rust_core] Installed: $WHEEL"
