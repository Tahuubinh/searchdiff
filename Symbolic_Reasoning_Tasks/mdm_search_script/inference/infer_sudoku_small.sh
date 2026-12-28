#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=02:30:00
#SBATCH --job-name=sudoku-small-infer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

conda activate diffusion

export WANDB_PROJECT="mdlm_search_sudoku"
export WANDB_START_METHOD="thread"
export WANDB_DISABLED=false
export WANDB_NAME="sudoku_mdm_eval"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO" || { echo "Repo not found: $REPO"; exit 1; }

export HF_HOME="${HF_HOME:-$REPO/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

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
OUT="$OUTROOT/sudoku_test_$(basename "$CKPT")"
mkdir -p "$OUT"

echo "[INFO] EXP:      $EXP"
echo "[INFO] CKPT:     $CKPT"
echo "[INFO] OUTROOT:  $OUTROOT"
echo "[INFO] OUT:      $OUT"

export PYTHONPATH="$REPO:$PYTHONPATH"


torchrun --standalone --nproc_per_node=1 src/train_bash.py \
  --stage mdm --overwrite_output_dir \
  --cache_dir ./cache \
  --model_name_or_path model_config_tiny \
  --do_predict \
  --dataset sudoku_test \
  --dataset_dir data \
  --cutoff_len 164 \
  --diffusion_steps 20 \
  --checkpoint_dir "$EXP" \
  --resume_from_checkpoint "$CKPT" \
  --output_dir "$OUT" \
  --per_device_eval_batch_size 32 \
  --remove_unused_columns False \
  --topk_decoding False \
  --seed 0 \
  --bon True \
  --bon_k 32 \
  --task sudoku \
  --local_search True

echo "[DONE] Eval finished. Results in: $OUT"
ls -lah "$OUT"
