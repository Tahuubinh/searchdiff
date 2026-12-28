#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=50:00:00
#SBATCH --job-name=3sat7-small-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

conda activate diffusion

# ---------- Weights & Biases ----------
export WANDB_PROJECT="mdlm_search__train_3sat7"
export WANDB_START_METHOD="thread"
export WANDB_DISABLED=false
export WANDB_NAME="mdlm_search__train_3sat7"



SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO" || { echo "Repo not found: $REPO"; exit 1; }

EXP="${EXP:-$REPO/outputs/3sat7-small}"
mkdir -p "$EXP"
echo "[INFO] Training to: $EXP"

# ---- train: vanilla diffusion on 3-SAT 7v ----
torchrun --standalone --nnodes=1 --nproc_per_node=1 src/train_bash.py \
  --stage mdm --overwrite_output_dir \
  --cache_dir ./cache \
  --model_name_or_path model_config_tiny \
  --finetuning_type full \
  --do_train \
  --dataset 3sat7_train \
  --cutoff_len 285 \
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
  --save_steps 10000 \
  --learning_rate 1e-3 \
  --num_train_epochs 600 \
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
CKPT=$(ls -d "$EXP"/checkpoint-* 2>/dev/null | sort -V | tail -n1)
echo "[INFO] Latest checkpoint: ${CKPT:-$EXP}"
