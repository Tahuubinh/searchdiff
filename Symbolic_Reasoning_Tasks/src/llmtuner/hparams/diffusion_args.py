from dataclasses import dataclass, field

@dataclass
class DiffusionArguments:
    r"""
    Arguments of Diffusion Models.
    """
    diffusion_steps: int = field(
        default=64,
        metadata={"help": "timesteps of diffusion models."}
    )
    decoding_strategy: str = field(
        default="stochastic0.5-linear",
        metadata={"help": "<topk_mode>-<schedule>"}
    )
    token_reweighting: bool = field(
        default=False,
        metadata={"help": "use focal loss for token-level reweighting"}
    )
    alpha: float = field(
        default=0.25,
        metadata={"help": "for focal loss"}
    )
    gamma: float = field(
        default=2,
        metadata={"help": "for focal loss"}
    )
    time_reweighting: str = field(
        default='original',
        metadata={"help": "use focal loss for token-level reweighting"}
    )
    topk_decoding: bool = field(
        default=False,
        metadata={"help": "use focal loss for token-level reweighting"}
    )
        # BoN Search 
    bon: bool = field(
        default=False,
        metadata={"help": "Enable Best-of-N sampling at each denoise step (choose best sample by task score)."}
    )
    bon_k: int = field(
        default=8,
        metadata={"help": "Number of candidates to draw for BoN when bon=True."}
    )
    task: str = field(
        default="auto",
        metadata={"help": "Task name for BoN scoring (e.g., sudoku, sat, countdown). 'auto' tries to infer."}
    )
    sat_n_vars: int = field(
        default=7,
        metadata={"help": "Number of SAT variables for sat task (e.g., 5 for 3sat5, 7 for 3sat7)."}
    )
    # Local Search (LS)
    local_search: bool = field(
        default=False,
        metadata={"help": "Enable greedy local search after BoN/argmax at each denoise step."}
    )
    last_step_only: bool = field(
        default=False,
        metadata={"help": "If True, apply BoN/local search only at the final denoising step."}
    )
    step_val: int = field(
        default=1,
        metadata={"help": "Number of local-search improvement steps to run per denoise step."}
    )
    ls_topk: int = field(
        default=6,
        metadata={"help": "Per-position candidate set size for LS (top-k tokens from model distribution)."}
    )
    def __post_init__(self):
        pass
