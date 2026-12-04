# Shared job environment, sourced by the sbatch scripts. Jobs are submitted from the project root.

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ROOT="$(cd "$ROOT" && pwd)"
cd "$ROOT"
module load python/3.12.4
PY="$ROOT/.venv/bin/python"
test -x "$PY"

# The ImageNet ResNet-50 weights must already be in .cache/torch, since jobs download nothing.
export TORCH_HOME="$ROOT/.cache/torch"
test -r "$TORCH_HOME/hub/checkpoints/resnet50-0676ba61.pth"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

gpu_check() {
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable in this allocation"; print(f"torch={torch.__version__} cuda_runtime={torch.version.cuda} gpu={torch.cuda.get_device_name(0)}")'
}
