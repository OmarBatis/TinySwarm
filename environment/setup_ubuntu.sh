#!/usr/bin/env bash
# Install the native Ubuntu 22.04 or 24.04 / WSL2 environment.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  echo "Run bash environment/setup_ubuntu.sh in its own process." >&2
  return 1
fi
set -Eeuo pipefail
trap 'printf "\nSetup stopped at line %s. Fix the error above and rerun this script before activating .venv.\n" "$LINENO" >&2' ERR

# A sourced ROS workspace can expose unrelated packages to the virtualenv.
# Limit this change to the installer and its child processes.
unset PYTHONPATH PYTHONHOME

TINYSWARM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TINYSWARM_VENV="$TINYSWARM_ROOT/.venv"
TINYSWARM_BLENDER_DIR="$TINYSWARM_ROOT/.tools/blender-4.3.2"
TINYSWARM_BOOTSTRAP="$TINYSWARM_ROOT/.tools/bootstrap"
TINYSWARM_UV_VERSION="0.13.15"
TINYSWARM_MANAGED_PYTHON="3.12.16"

if [[ ! -f "$TINYSWARM_ROOT/run.py" || ! -f "$TINYSWARM_ROOT/requirements.txt" ]]; then
  echo "Place this file at TinySwarm/environment/setup_ubuntu.sh, then run it from your project." >&2
  exit 1
fi

if [[ ! -r /etc/os-release ]]; then
  echo "This script requires Ubuntu 22.04 or 24.04 (native Linux or WSL2)." >&2
  exit 1
fi
source /etc/os-release
if [[ "${ID:-}" != "ubuntu" || ( "${VERSION_ID:-}" != "22.04" && "${VERSION_ID:-}" != "24.04" ) ]]; then
  echo "Supported native targets: Ubuntu 22.04 and 24.04. Detected: ${PRETTY_NAME:-unknown}." >&2
  echo "Use a supported Ubuntu WSL2 distribution or the Docker environment." >&2
  exit 1
fi
if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "The pinned Blender package requires x86_64. The numerical Python code can run on other architectures separately." >&2
  exit 1
fi

# Reuse a working 3.12 environment, but never replace an unrelated one.
if [[ -e "$TINYSWARM_VENV" || -L "$TINYSWARM_VENV" ]]; then
  if [[ ! -x "$TINYSWARM_VENV/bin/python" ]] || ! "$TINYSWARM_VENV/bin/python" -c \
    'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
    echo "Existing .venv is incomplete or does not use Python 3.12." >&2
    echo "Rename it to keep a backup, then rerun setup. No environment was deleted." >&2
    exit 1
  fi
fi

if [[ "$VERSION_ID" == "22.04" ]]; then
  TINYSWARM_PYTHON_PACKAGES=(python3 python3-venv)
  TINYSWARM_GLIB_PACKAGE=libglib2.0-0
else
  TINYSWARM_PYTHON_PACKAGES=(python3.12 python3.12-venv)
  TINYSWARM_GLIB_PACKAGE=libglib2.0-0t64
fi

TINYSWARM_SUDO=()
if (( EUID != 0 )); then
  command -v sudo >/dev/null || { echo "sudo is required to install Ubuntu packages." >&2; exit 1; }
  TINYSWARM_SUDO=(sudo)
fi

"${TINYSWARM_SUDO[@]}" apt-get update
"${TINYSWARM_SUDO[@]}" apt-get install -y --no-install-recommends \
  "${TINYSWARM_PYTHON_PACKAGES[@]}" ca-certificates ffmpeg gcc libc6-dev \
  fonts-dejavu-core libfontconfig1 libfreetype6 libgomp1 \
  libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglx-mesa0 \
  libx11-6 libxext6 libxi6 libxrender1 libxfixes3 libxrandr2 libxcursor1 \
  libxxf86vm1 libxkbcommon0 libsm6 libice6 "$TINYSWARM_GLIB_PACKAGE" \
  libwayland-client0 libwayland-cursor0 libwayland-egl1 libdecor-0-0

if [[ ! -x "$TINYSWARM_VENV/bin/python" ]]; then
  if [[ "$VERSION_ID" == "22.04" ]]; then
    mkdir -p "$TINYSWARM_ROOT/.tools"
    if [[ ! -x "$TINYSWARM_BOOTSTRAP/bin/python" ]]; then
      /usr/bin/python3 -m venv "$TINYSWARM_BOOTSTRAP"
    fi
    if ! "$TINYSWARM_BOOTSTRAP/bin/python" -c 'import pip' >/dev/null 2>&1; then
      "$TINYSWARM_BOOTSTRAP/bin/python" -m ensurepip --upgrade
    fi
    "$TINYSWARM_BOOTSTRAP/bin/python" -I -m pip install --only-binary=:all: \
      "uv==$TINYSWARM_UV_VERSION"
    export UV_PYTHON_INSTALL_DIR="$TINYSWARM_ROOT/.tools/python"
    export UV_CACHE_DIR="$TINYSWARM_ROOT/.tools/uv-cache"
    "$TINYSWARM_BOOTSTRAP/bin/uv" --no-config python install --no-bin \
      "$TINYSWARM_MANAGED_PYTHON"
    "$TINYSWARM_BOOTSTRAP/bin/uv" --no-config venv --managed-python \
      --python "$TINYSWARM_MANAGED_PYTHON" --seed "$TINYSWARM_VENV"
  else
    python3.12 -m venv "$TINYSWARM_VENV"
  fi
fi
"$TINYSWARM_VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "The existing .venv must use Python 3.12"'
if ! "$TINYSWARM_VENV/bin/python" -c 'import pip' >/dev/null 2>&1; then
  "$TINYSWARM_VENV/bin/python" -m ensurepip --upgrade
fi
"$TINYSWARM_VENV/bin/python" -I -m pip install --only-binary=:all: \
  -r "$TINYSWARM_ROOT/requirements.txt" -c "$TINYSWARM_ROOT/environment/constraints.txt"
"$TINYSWARM_VENV/bin/python" -I -m pip check
"$TINYSWARM_VENV/bin/python" -I "$TINYSWARM_ROOT/environment/install_blender.py" \
  --destination "$TINYSWARM_BLENDER_DIR"
ln -sfn "$TINYSWARM_BLENDER_DIR/blender" "$TINYSWARM_VENV/bin/blender"
mkdir -p "$TINYSWARM_ROOT/outputs"
"$TINYSWARM_VENV/bin/python" --version
"$TINYSWARM_BLENDER_DIR/blender" --version

printf '\nEnvironment is ready. Run bash start.sh from the project directory.\n'
