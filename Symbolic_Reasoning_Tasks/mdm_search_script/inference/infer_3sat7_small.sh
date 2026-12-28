#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=01:40:00
#SBATCH --job-name=3sat7-small-infer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

module load miniforge/24.3.0-py3.11
conda activate diffusion

export WANDB_PROJECT="mdlm_search_3sat7_tiny_inference"
export WANDB_START_METHOD="thread"
export WANDB_DISABLED=false
export WANDB_NAME="3sat7_mdm_tiny_eval"


SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO" || { echo "Repo not found: $REPO"; exit 1; }

# Pass the checkpoint as CKPT=/path/to/checkpoint or as the first argument.
CKPT="${CKPT:-${1:-}}"
if [[ -z "$CKPT" ]]; then
  echo "Usage: CKPT=/path/to/checkpoint sbatch $0" >&2
  echo "   or: sbatch $0 /path/to/checkpoint" >&2
  exit 2
fi
EXP="${EXP:-$(dirname -- "$CKPT")}"

# inference output root
OUTROOT="${OUTROOT:-$REPO/outputs/inference}"
OUT="$OUTROOT/3sat7_test_$(basename "$CKPT")"
mkdir -p "$OUT"

echo "[INFO] EXP:      $EXP"
echo "[INFO] CKPT:     $CKPT"
echo "[INFO] OUTROOT:  $OUTROOT"
echo "[INFO] OUT:      $OUT"

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REPO"

torchrun --standalone --nproc_per_node=1 src/train_bash.py \
  --stage mdm --overwrite_output_dir \
  --cache_dir ./cache \
  --model_name_or_path model_config_tiny \
  --checkpoint_dir "$CKPT" \
  --resume_from_checkpoint "$CKPT" \
  --do_predict \
  --dataset 3sat7_test \
  --dataset_dir data \
  --cutoff_len 285 \
  --diffusion_steps 20 \
  --output_dir "$OUT" \
  --per_device_eval_batch_size 32 \
  --remove_unused_columns False \
  --topk_decoding False \
  --seed 0 \
  --bon True \
  --task sat \
  --bon_k 32 \
  --sat_n_vars 7 \
  --local_search True

echo "[DONE] Eval finished. Results in: $OUT"
ls -lah "$OUT"
