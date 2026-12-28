# Symbolic Reasoning with SearchDiff

This directory contains the code for training, evaluating, and applying
Search-Augmented Masked Diffusion (SearchDiff) to symbolic reasoning tasks. The
included applications cover Sudoku and Boolean satisfiability (3SAT).

SearchDiff is introduced in
[Search-Augmented Masked Diffusion Models for Constrained Generation](https://arxiv.org/abs/2602.02727).
It is a training-free inference framework that incorporates task-specific search
into the reverse denoising process of a pretrained masked diffusion model.

## Attribution

This implementation builds on the models, symbolic tasks, and code introduced
in [Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning](https://arxiv.org/abs/2410.14157)
by Jiacheng Ye, Jiahui Gao, Shansan Gong, Lin Zheng, Xin Jiang, Zhenguo Li, and
Lingpeng Kong (ICLR 2025). Its original implementation is available in
[HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar).

## Repository layout

- `src/`: masked diffusion training and inference implementation.
- `src/llmtuner/tuner/mdm/trainer.py`: SearchDiff integration in the denoising
  and generation procedure.
- `tasks/sudoku/`: Sudoku parsing and constraint scoring.
- `tasks/sat/`: Boolean SAT parsing and constraint scoring.
- `mdm_search_script/train/`: reproducible Sudoku and 3SAT7 training launchers.
- `mdm_search_script/inference/`: SearchDiff inference launchers.
- `scripts/`: additional scripts inherited from the symbolic reasoning
  implementation of *Beyond Autoregression*.

## Installation

The pinned environment uses Python 3.10, PyTorch 1.13.1, and CUDA 11.7. From
this directory, create the environment with:

```bash
conda create -n diffusion python=3.10 -y
conda activate diffusion
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu117 \
  -r requirements.txt
```

The launchers use Slurm defaults for a single GPU. Adjust the partition, time,
and GPU directives in `mdm_search_script/` for your cluster if necessary.

## Data

Download the symbolic reasoning data from
[Google Drive](https://drive.google.com/file/d/1b0OIlYL76rVVuNYIfIb-L_Ptdg6k_y0c/view?usp=sharing),
extract it, and place the resulting `data/` directory here:

```text
Symbolic_Reasoning_Tasks/
├── data/
├── src/
└── tasks/
```

## Download the Sudoku checkpoint

The trained Sudoku masked diffusion checkpoint used by SearchDiff is hosted at
[michael777/searchdiff-sudoku](https://huggingface.co/michael777/searchdiff-sudoku).
From this directory, download it with:

```bash
hf download michael777/searchdiff-sudoku \
  --local-dir checkpoints/sudoku
```

The model requires this repository's custom masked diffusion and tokenizer
implementation; it is not intended for direct use with a standard Transformers
text-generation pipeline.

## Sudoku inference

Submit SearchDiff inference with the downloaded checkpoint:

```bash
sbatch mdm_search_script/inference/infer_sudoku_small.sh \
  "$(pwd)/checkpoints/sudoku"
```

The launcher enables Best-of-N sampling and local search by default and writes
results to `outputs/inference/`. You can also provide the checkpoint through an
environment variable:

```bash
CKPT="$(pwd)/checkpoints/sudoku" \
  sbatch mdm_search_script/inference/infer_sudoku_small.sh
```

The relevant SearchDiff arguments are:

```text
--task sudoku
--bon True
--bon_k 32
--local_search True
```

## 3SAT7 inference

After training or otherwise obtaining a compatible 3SAT7 checkpoint, run:

```bash
sbatch mdm_search_script/inference/infer_3sat7_small.sh \
  /absolute/path/to/3sat7/checkpoint
```

The corresponding task-specific arguments are:

```text
--task sat
--sat_n_vars 7
--bon True
--bon_k 32
--local_search True
```

## Training

The provided launchers train the small masked diffusion models and place their
outputs under `outputs/` by default:

```bash
# Sudoku
sbatch mdm_search_script/train/train_diffusion_sudoku_small.sh

# 3SAT with seven variables
sbatch mdm_search_script/train/train_diffusion_3sat7_small.sh
```

Override the default training output directory by exporting `EXP` when
submitting a job, for example:

```bash
EXP="$(pwd)/outputs/my-sudoku-run" \
  sbatch mdm_search_script/train/train_diffusion_sudoku_small.sh
```

## Citation

If you use the SearchDiff inference framework, cite:

```bibtex
@article{ta2026searchdiff,
  title={Search-Augmented Masked Diffusion Models for Constrained Generation},
  author={Ta, Huu Binh and Cardei, Michael and Velasquez, Alvaro and Fioretto, Ferdinando},
  journal={arXiv preprint arXiv:2602.02727},
  year={2026}
}
```

This work is built on top off:

```bibtex
@inproceedings{ye2025beyond,
  title={Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning},
  author={Ye, Jiacheng and Gao, Jiahui and Gong, Shansan and Zheng, Lin and Jiang, Xin and Li, Zhenguo and Kong, Lingpeng},
  booktitle={International Conference on Learning Representations},
  year={2025}
}
```

## License

This code is released under the Apache License 2.0. See `LICENSE` for details.
