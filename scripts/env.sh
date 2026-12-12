CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset VIRTUAL_ENV
export PYTHONNOUSERSITE=1
export TORCH_HOME="$CODE_ROOT/.cache/torch"
export XDG_CACHE_HOME="$CODE_ROOT/.cache/xdg"
export MPLCONFIGDIR="$CODE_ROOT/.cache/mpl"
export NILEARN_DATA="$CODE_ROOT/.cache/nilearn"
export MNE_DATA="$CODE_ROOT/.cache/mne"
export MNE_HOME="$CODE_ROOT/.cache/mne"
export PIP_CACHE_DIR="$CODE_ROOT/.cache/pip"
if [ -x "$CODE_ROOT/.venv/bin/python" ]; then
    PYTHON="$CODE_ROOT/.venv/bin/python"
else
    PYTHON="$CODE_ROOT/.venv/Scripts/python.exe"
fi
