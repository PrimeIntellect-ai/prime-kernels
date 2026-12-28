#!/usr/bin/env bash
# Build flash-attn (FlashAttention 2) as a wheel.
#
# Pinned to v2.8.3, the version prime-rl's `flash-attn` extra expects. Dao-AILab's own
# release wheels stop at torch 2.10, and prime-rl is on torch 2.14, so we build it here.
#
# Two changes to the upstream tree before building:
# - setup.py compiles with -std=c++17, but torch 2.14's headers need C++20.
# - flash_attn/cute (FlashAttention 4) is dropped: prime-rl installs it separately as
#   the flash-attn-4 package, which owns that directory.
#
# Usage:
#   bash scripts/build_flash_attn.sh --wheel-dir dist
#
# Options:
#   --ref REF        flash-attention git tag or commit (default: v2.8.3)
#   --wheel-dir DIR  Output wheel to DIR (default: ./dist)
#
# Set FLASH_ATTN_CUDA_ARCHS to control the arch list (default: "80;90;100;120": Ampere,
# Hopper, datacenter Blackwell, workstation Blackwell). The wheel version carries the
# CUDA and torch it was built against (e.g. 2.8.3+cu130torch2.14), since flash-attn's
# own version string does not change across ABI bumps. When MAX_JOBS is unset it is
# sized from available memory at 24 GB per nvcc job: with NVCC_THREADS=4 a job averaged
# 14 GB on an H100 node, and 16 GB per job still ran CI's aarch64 runner out of memory
# (setup.py's own default assumes 9 GB).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

FLASH_ATTN_GIT_REF="v2.8.3"
WHEEL_DIR="$REPO_ROOT/dist"

while [[ $# -gt 0 ]]; do
    case $1 in
        --ref)       FLASH_ATTN_GIT_REF="$2"; shift 2 ;;
        --wheel-dir) WHEEL_DIR="$2";          shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80;90;100;120}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export NVCC_THREADS="${NVCC_THREADS:-4}"
if [ -z "${MAX_JOBS:-}" ]; then
    AVAILABLE_GB=$(awk '/MemAvailable/ {print int($2 / 1024 / 1024)}' /proc/meminfo)
    JOBS_BY_MEMORY=$((AVAILABLE_GB / 24))
    JOBS_BY_CPU=$(($(nproc) / NVCC_THREADS))
    MAX_JOBS=$((JOBS_BY_MEMORY < JOBS_BY_CPU ? JOBS_BY_MEMORY : JOBS_BY_CPU))
    MAX_JOBS=$((MAX_JOBS < 1 ? 1 : MAX_JOBS))
fi
export MAX_JOBS

TORCH_ABI=$(python -c 'import torch; v = torch.__version__.split("+")[0].split("."); print(f"cu{torch.version.cuda.replace(".", "")}torch{v[0]}.{v[1]}")')
export FLASH_ATTN_LOCAL_VERSION="$TORCH_ABI"

echo "================================================================"
echo " Building flash-attn (${FLASH_ATTN_GIT_REF}+${FLASH_ATTN_LOCAL_VERSION})"
echo " Arch list: ${FLASH_ATTN_CUDA_ARCHS}"
echo " CPUs: $(nproc), available memory: $(awk '/MemAvailable/ {print int($2 / 1024 / 1024)}' /proc/meminfo) GB"
echo " MAX_JOBS: ${MAX_JOBS}, NVCC_THREADS: ${NVCC_THREADS}"
echo "================================================================"

# setup.py imports these at build time, and --no-build-isolation does not install them.
uv pip install packaging psutil einops

TMPDIR=$(mktemp -d)
cleanup() { rm -rf "$TMPDIR"; }
trap cleanup EXIT

SRC="$TMPDIR/flash-attention"
git clone https://github.com/Dao-AILab/flash-attention.git "$SRC"
git -C "$SRC" checkout "$FLASH_ATTN_GIT_REF"
git -C "$SRC" submodule update --init csrc/cutlass

grep -q -- '-std=c++17' "$SRC/setup.py" || { echo "ERROR: -std=c++17 not found in setup.py" >&2; exit 1; }
sed -i 's/-std=c++17/-std=c++20/g' "$SRC/setup.py"
rm -rf "$SRC/flash_attn/cute"

mkdir -p "$WHEEL_DIR"
uv build --no-build-isolation --wheel --out-dir "$WHEEL_DIR" "$SRC"
echo ""
echo "Wheel built:"
ls -lh "$WHEEL_DIR"/flash_attn-*.whl
echo "================================================================"
echo " flash-attn build complete"
echo "================================================================"
