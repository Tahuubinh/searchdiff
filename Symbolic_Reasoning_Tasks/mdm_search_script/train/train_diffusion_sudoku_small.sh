#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --job-name=sudoku-small-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# --- env ---
conda activate diffusion

# ---------- Weights & Biases ----------
export WANDB_PROJECT="mdlm_search_train_sudoku"
export WANDB_START_METHOD="thread"
export WANDB_DISABLED=false
export WANDB_NAME="sudoku_mdm"


# --- paths ---
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO" || { echo "Repo not found: $REPO"; exit 1; }

EXP="${EXP:-$REPO/outputs/sudoku-small}"
mkdir -p "$EXP"

# ---- train: vanilla diffusion on Sudoku (resume) ----
torchrun --standalone --nnodes=1 --nproc_per_node=1 src/train_bash.py \
  --stage mdm \
  --cache_dir ./cache \
  --model_name_or_path model_config_tiny \
  --finetuning_type full \
  --do_train \
  --dataset sudoku_train \
  --cutoff_len 164 \
  --output_dir "$EXP" \
  --overwrite_cache \
  --per_device_train_batch_size 128 \
  --gradient_accumulation_steps 1 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --val_size 448 \
  --per_device_eval_batch_size 32 \
  --evaluation_strategy steps \
  --eval_steps 100 \
  --save_steps 5000 \
  --learning_rate 1e-3 \
  --num_train_epochs 300 \
  --plot_loss \
  --preprocessing_num_workers 4 \
  --fp16 \
  --save_total_limit 100 \
  --remove_unused_columns False \
  --diffusion_steps 20 \
  --save_safetensors False \
  --token_reweighting False \
  --time_reweighting none \
  --topk_decoding False \
  --seed 0 \
  --data_seed 0

echo "[DONE] Training finished. EXP: $EXP"
NEWCKPT=$(ls -d "$EXP"/checkpoint-* 2>/dev/null | sort -V | tail -n1)
echo "[INFO] Latest checkpoint: ${NEWCKPT:-$EXP}"
