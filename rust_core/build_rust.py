#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build (and optionally install) the optional c2c_rust_core wheel - Linux, Windows and macOS (L9.607 X16).

The native core is OPTIONAL: without it every node runs its Python path. See rust_core/BUILD.md.

Usage (run with the Python that ComfyUI uses, or pass it with --python):
    python rust_core/build_rust.py                    # build + install into this Python
    python rust_core/build_rust.py --no-install       # build the wheel only (rust_core/dist/)
    python rust_core/build_rust.py --python C:/ComfyUI/python_embeded/python.exe

Needs: a Rust toolchain (rustup, cargo on PATH or in ~/.cargo/bin) and maturin 1.7-1.x importable by the Python
running this script (``pip install "maturin>=1.7,<2"``, ideally in a separate venv). The build is --locked to
Cargo.lock, so two builds of the same commit use the same crate versions.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _maturin_cmd() -> list:
    exe = shutil.which("maturin")
    if exe:
        return [exe]
    try:
        import maturin  # noqa: F401
        return [sys.executable, "-m", "maturin"]
    except Exception:  # noqa: BLE001
        sys.exit('maturin not found: pip install "maturin>=1.7,<2" (a separate venv is fine), then re-run.')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", default=sys.executable, help="interpreter to build for (default: this one)")
    ap.add_argument("--out", default=str(HERE / "dist"), help="wheel output folder")
    ap.add_argument("--no-install", action="store_true", help="only build the wheel")
    args = ap.parse_args()

    env = dict(os.environ)
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir():
        env["PATH"] = str(cargo_bin) + os.pathsep + env.get("PATH", "")
    if not shutil.which("cargo", path=env["PATH"]):
        sys.exit("cargo not found: install Rust with rustup (https://rustup.rs), then re-run.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    before = set(glob.glob(str(out / "c2c_rust_core-*.whl")))
    cmd = _maturin_cmd() + ["build", "--release", "--locked", "-i", args.python, "--out", str(out)]
    print("[c2c_rust_core]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(HERE), env=env, check=True)
    wheels = sorted(glob.glob(str(out / "c2c_rust_core-*.whl")), key=os.path.getmtime)
    new = [w for w in wheels if w not in before] or wheels[-1:]
    if not new:
        sys.exit("no wheel was produced")
    wheel = new[-1]
    print("[c2c_rust_core] built", wheel, flush=True)
    if not args.no_install:
        subprocess.run([args.python, "-m", "pip", "install", "--force-reinstall", "--no-deps", wheel], check=True)
        subprocess.run([args.python, "-c", "import c2c_rust_core as m; print('[c2c_rust_core] PARITY_VERSION',"
                        " getattr(m, 'PARITY_VERSION', None))"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
