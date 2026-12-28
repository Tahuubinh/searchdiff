import os
import json
import csv
import torch
import numpy as np
import torch.nn as nn
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from torch.utils.data import Dataset
from transformers import Trainer
from torch import nn
from transformers.data.data_collator import DataCollator
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import EvalPrediction
from transformers.training_args import TrainingArguments
from llmtuner.extras.constants import IGNORE_INDEX
from llmtuner.extras.logging import get_logger
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
import torch.nn.functional as F

#Imports for MDLM Search
from importlib import import_module




logger = get_logger(__name__)

class CustomDiffusionTrainer(Trainer):
    def __init__(
        self,
        diff_args,
        model: Union[PreTrainedModel, nn.Module] = None,
        args: TrainingArguments = None,
        data_collator: Optional[DataCollator] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Union[Dataset, Dict[str, Dataset]]] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        model_init: Optional[Callable[[], PreTrainedModel]] = None,
        compute_metrics: Optional[Callable[[EvalPrediction], Dict]] = None,
        callbacks: Optional[List[TrainerCallback]] = None,
        optimizers: Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ):
        super().__init__(model, args, data_collator, train_dataset, eval_dataset, tokenizer, model_init, compute_metrics, callbacks, optimizers, preprocess_logits_for_metrics)
        self.diff_args = diff_args
        self._reset_ls_correction_stats()
        print(self.diff_args)

    def _reset_ls_correction_stats(self):
        self._ls_timestep_stats = {}

    def _record_ls_stats(self, timestep: int, ls_stats: Dict[str, List[Union[int, float, bool]]]) -> None:
        slot = self._ls_timestep_stats.setdefault(
            timestep,
            {
                "num_samples": 0,
                "num_samples_improved": 0,
                "num_moves_accepted": 0,
                "sum_score_drop": 0.0,
                "sum_score_drop_improved_only": 0.0,
                "sum_start_score": 0.0,
                "sum_final_score": 0.0,
            },
        )

        sample_improved = ls_stats["sample_improved"]
        accepted_moves = ls_stats["accepted_moves"]
        score_drop = ls_stats["score_drop"]
        start_score = ls_stats["start_score"]
        final_score = ls_stats["final_score"]

        slot["num_samples"] += len(sample_improved)
        slot["num_samples_improved"] += int(sum(1 for x in sample_improved if x))
        slot["num_moves_accepted"] += int(sum(accepted_moves))
        slot["sum_score_drop"] += float(sum(score_drop))
        slot["sum_score_drop_improved_only"] += float(
            sum(drop for improved, drop in zip(sample_improved, score_drop) if improved)
        )
        slot["sum_start_score"] += float(sum(start_score))
        slot["sum_final_score"] += float(sum(final_score))

    def _save_ls_correction_stats(self) -> None:
        if not self.is_world_process_zero():
            return
        if not getattr(self, "_ls_timestep_stats", None):
            return

        rows = []
        for timestep in sorted(self._ls_timestep_stats.keys(), reverse=True):
            slot = self._ls_timestep_stats[timestep]
            num_samples = slot["num_samples"]
            num_samples_improved = slot["num_samples_improved"]
            row = {
                "timestep": timestep,
                "num_samples": num_samples,
                "num_samples_improved": num_samples_improved,
                "num_moves_accepted": slot["num_moves_accepted"],
                "improvement_rate": (num_samples_improved / num_samples) if num_samples else 0.0,
                "mean_score_drop_all": (slot["sum_score_drop"] / num_samples) if num_samples else 0.0,
                "mean_score_drop_improved_only": (
                    slot["sum_score_drop_improved_only"] / num_samples_improved
                ) if num_samples_improved else 0.0,
                "mean_start_score": (slot["sum_start_score"] / num_samples) if num_samples else 0.0,
                "mean_final_score": (slot["sum_final_score"] / num_samples) if num_samples else 0.0,
            }
            rows.append(row)

        total_samples = int(sum(row["num_samples"] for row in rows))
        total_improved = int(sum(row["num_samples_improved"] for row in rows))
        total_moves = int(sum(row["num_moves_accepted"] for row in rows))
        summary = {
            "task": self._task_name(),
            "diffusion_steps": int(getattr(self.diff_args, "diffusion_steps", 0)),
            "local_search": bool(getattr(self.diff_args, "local_search", False)),
            "last_step_only": bool(getattr(self.diff_args, "last_step_only", False)),
            "ls_step_budget": int(getattr(self.diff_args, "step_val", 0)),
            "ls_topk": int(getattr(self.diff_args, "ls_topk", 0)),
            "total_timestep_sample_records": total_samples,
            "total_samples_improved": total_improved,
            "total_moves_accepted": total_moves,
            "overall_improvement_rate": (total_improved / total_samples) if total_samples else 0.0,
            "per_timestep": rows,
        }

        json_path = os.path.join(self.args.output_dir, "ls_corrections_by_timestep.json")
        csv_path = os.path.join(self.args.output_dir, "ls_corrections_by_timestep.csv")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "timestep",
                    "num_samples",
                    "num_samples_improved",
                    "num_moves_accepted",
                    "improvement_rate",
                    "mean_score_drop_all",
                    "mean_score_drop_improved_only",
                    "mean_start_score",
                    "mean_final_score",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        logger.info(f"Saving LS correction summary to {json_path}")
        logger.info(f"Saving LS correction summary CSV to {csv_path}")

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        return_outputs: Optional[bool] = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        r"""
        Computes diffusion loss.
        """
        final_loss = self.inner_forward(model, inputs)
        return final_loss
    
    def q_sample(self, inputs, t, maskable_mask):
        x_0 = inputs["input_ids"]
        u = torch.rand_like(x_0, dtype=torch.float) # t/T prob to mask
        t_mask = (u < ((t+1) / self.diff_args.diffusion_steps)[:, None]) & maskable_mask
        x_t = x_0.masked_fill(t_mask, self.tokenizer.mask_token_id)
        return x_t, t, t_mask  #  True means it's "MASK" token and should have loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        r"""
        rewrite prediction_step for eval loss
        """
        model.eval()
        labels = inputs['input_ids'].masked_fill(inputs['src_mask'].bool(), self.tokenizer.pad_token_id)
        with torch.no_grad():
            # import pdb; pdb.set_trace();
            final_loss = self.inner_forward(model, inputs)
            if prediction_loss_only:
                preds = None
            else:
                preds = self.generate_samples(inputs)
        # ignore the source part when calculating metric and saving
        preds = preds.masked_fill(inputs['src_mask'].bool(), self.tokenizer.pad_token_id)
        return final_loss, preds, labels

    def predict(self, *args, **kwargs):
        self._reset_ls_correction_stats()
        return super().predict(*args, **kwargs)
    
    def save_predictions(
        self,
        predict_results: "PredictionOutput"
    ) -> None:
        r"""
        Saves model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info(f"Saving prediction results to {output_prediction_file}")

        preds = np.where(predict_results.predictions != IGNORE_INDEX, predict_results.predictions, self.tokenizer.pad_token_id)
        labels = np.where(predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.tokenizer.pad_token_id)

        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True, clean_up_tokenization_spaces=True)

        with open(output_prediction_file, "w", encoding="utf-8") as writer:
            res: List[str] = []
            for pred, label in zip(decoded_preds, decoded_labels):
                res.append(json.dumps({"label": label, "predict": pred}, ensure_ascii=False))
            writer.write("\n".join(res))

        self._save_ls_correction_stats()

    def inner_forward(
        self,
        model,
        inputs
    ):
        x = inputs["input_ids"]
        src_mask = inputs["src_mask"].bool()
        batch_size = x.size(0)

        if isinstance(model, DDP):
            vocab_size = model.module.vocab_size
        else:
            vocab_size = model.vocab_size
        num_timesteps = self.diff_args.diffusion_steps

        t = torch.randint(0, num_timesteps, (batch_size, ), device=x.device)
        x_t, t, loss_mask = self.q_sample(inputs, t, maskable_mask=~src_mask)

        attention_mask = torch.ones_like(x_t) 

        logits = model(x_t, t, attention_mask=attention_mask)
        logits = torch.cat([logits[:,0:1], logits[:,:-1]], dim=1)

        loss = F.cross_entropy(logits.reshape(-1, vocab_size), x.reshape(-1), reduction="none").float()   # num_masked samples
        
        loss = loss.masked_fill(~loss_mask.reshape(-1), 0)
        
        if self.diff_args.token_reweighting:
            loss = self.diff_args.alpha * (1 - torch.exp(-loss)) ** self.diff_args.gamma * loss

        if self.diff_args.time_reweighting == 'original':
            weight = 1 / (t+1)[:, None].float()
        elif self.diff_args.time_reweighting == 'linear':
            weight = (num_timesteps - t)[:, None].float()
        else:
            weight = t.new_ones((batch_size, 1)).float()

        weight = weight.expand(loss_mask.size())  # b,n, only [MASK] position have loss
        loss = (loss * weight.reshape(-1)).sum() / loss_mask.sum()   # avg token loss
        return loss


    def generate_samples(self, inputs):
        """
        Diffusion sampling with optional Best-of-N (BoN) selection of x0 at each step,
        and optional Local Search (LS) refinement after BoN and before unmask.
        """
        self.model.cuda()
        self.model.eval()

        # debug knobs for verbosity 
        debug = True
        debug_idx = 0
        debug_every_step = True
        debug_steps = set([self.diff_args.diffusion_steps - 1, 0])

        x = inputs["input_ids"].cuda()
        src_mask = inputs["src_mask"].bool().cuda()
        attention_mask = torch.ones_like(x)
        batch_size = x.size(0)

        # all positions we are ever allowed to edit (non-src)
        init_maskable_mask = maskable_mask = ~src_mask

        # LS hparams
        ls_on = bool(getattr(self.diff_args, "local_search", False))
        ls_steps = int(getattr(self.diff_args, "step_val", 1))
        ls_topk = int(getattr(self.diff_args, "ls_topk", 16))
        last_step_only = bool(getattr(self.diff_args, "last_step_only", False))

        # sanity
        if self.diff_args.bon:
            if self._task_name() not in ("sudoku", "sat"):
                raise ValueError(
                    f"BoN currently only implemented for task='sudoku' or 'sat', got {self.diff_args.task}"
                )

        for t in range(self.diff_args.diffusion_steps - 1, -1, -1):
            with torch.no_grad():
                if t == self.diff_args.diffusion_steps - 1:
                    # first step, all positions except src are [MASK]
                    xt = x.masked_fill(maskable_mask, self.tokenizer.mask_token_id)

                do_print = debug and (debug_every_step or (t in debug_steps))
                if do_print:
                    print(f"\n===== t={t+1} =====")
                    print("t(in):", self.tokenizer.decode(xt[debug_idx].tolist(), skip_special_tokens=False))
                    _ = self._debug_parse_and_print(xt[debug_idx], tag="xt_in", t=t)

                # model forward
                t_tensor = torch.full((batch_size,), t, device=x.device)
                logits = self.model(xt, t_tensor, attention_mask=attention_mask)
                logits = torch.cat([logits[:, 0:1], logits[:, :-1]], dim=1)

                logprobs = torch.log_softmax(logits, dim=-1)
                logprobs[:, :, self.tokenizer.vocab_size:] = -1000  # keep existing clamp

                # Build x0 (either argmax or BoN)
                search_on_this_step = (not last_step_only) or (t == 0)

                # No BoN or search disabled for this step
                if (not self.diff_args.bon) or (not search_on_this_step):
                    x0_scores, x0 = logprobs.max(-1)
                    x0 = xt.masked_scatter(maskable_mask, x0[maskable_mask])
                # BoN
                else:
                    task = self._task_name()
                    if task == "sudoku":
                        x0, x0_scores = self._bon_select_x0_sudoku(
                            xt=xt, logprobs=logprobs, maskable_mask=maskable_mask,
                            k=self.diff_args.bon_k, do_print=do_print, debug_idx=debug_idx, t=t
                        )
                    elif task == "sat":
                        x0, x0_scores = self._bon_select_x0_sat(
                            xt=xt, logprobs=logprobs, maskable_mask=maskable_mask,
                            k=self.diff_args.bon_k, do_print=do_print, debug_idx=debug_idx, t=t
                        )
                    else:
                        raise ValueError(f"BoN not implemented for task={task}")

                if do_print:
                    print("x0(pre-LS):", self.tokenizer.decode(x0[debug_idx].tolist(), skip_special_tokens=False))
                    _ = self._debug_parse_and_print(x0[debug_idx], tag="x0_pre_ls", t=t)

                # Local Search (If chosen): BoN -> LS -> Unmask
                if search_on_this_step and ls_on and ls_steps > 0:
                    x0, ls_stats = self._local_search_x0(
                        x0=x0,
                        logprobs=logprobs,                     # use current step distribution
                        init_maskable_mask=init_maskable_mask, # allow editing any non-src position
                        steps=ls_steps,
                        topk=ls_topk,
                        do_print=do_print,
                        debug_idx=debug_idx,
                        t=t,
                    )
                    self._record_ls_stats(t + 1, ls_stats)

                    # update x0_scores after LS
                    x0_scores = logprobs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

                    if do_print:
                        print("x0(post-LS):", self.tokenizer.decode(x0[debug_idx].tolist(), skip_special_tokens=False))
                        _ = self._debug_parse_and_print(x0[debug_idx], tag="x0_post_ls", t=t)

                    # Alloq LS to update prevously unmasked tokens
                    already_unmasked = init_maskable_mask & (~maskable_mask) 
                    xt[already_unmasked] = x0[already_unmasked]

                # Unmask step
                if t > 0:
                    if self.diff_args.topk_decoding:
                        xt = topk_decoding(
                            x0,
                            x0_scores,
                            self.diff_args.decoding_strategy,
                            init_maskable_mask,
                            t,
                            self.diff_args.diffusion_steps,
                            self.tokenizer.mask_token_id,
                        )
                    else:
                        unmask_prob = 1 / (t + 1)
                        mask_to_x0 = torch.rand(xt.shape, device=xt.device) < unmask_prob
                        mask_to_x0 = torch.bitwise_and(mask_to_x0, maskable_mask)

                        xt[mask_to_x0] = x0[mask_to_x0]
                        maskable_mask.masked_fill_(mask_to_x0, False)
                else:
                    xt = x0

        return xt




    def _task_name(self) -> str:
        t = (self.diff_args.task or "").lower()
        if t in ("sudoku",):
            return "sudoku"
        if t.startswith("sat") or t.startswith("3sat"):
            return "sat"
        return t


    def _get_task_fns(self):
        """
        Returns (parse_fn, score_fn, debug_print_fn)
        parse_fn:  text -> state
        score_fn:  state -> float
        debug_print_fn: prints task-specific useful info
        """
        task = self._task_name()

        if task == "sudoku":
            parse_fn = import_module("tasks.sudoku.parse").parse_sudoku
            score_fn = import_module("tasks.sudoku.score").sudoku_violation_score
            vio_fn   = import_module("tasks.sudoku.score").sudoku_violation_count

            def dbg(st):
                blanks = st.grid.count("0")
                viol = vio_fn(st)
                sc = score_fn(st)
                print(f"    blanks={blanks} violations={viol} score={sc}")
                if st.givens is not None:
                    print(f"    givens(81)={st.givens}")
                print(f"    grid(81)  ={st.grid}")

            return parse_fn, score_fn, dbg

        # Currently only verified for 7 variables for sat
        if task == "sat":
            n = int(getattr(self.diff_args, "sat_n_vars", 7)) 

            parse_fn = import_module("tasks.sat.parse").parse_sat
            score_fn = import_module("tasks.sat.score").sat_violation_score
            stats_fn = import_module("tasks.sat.score").sat_clause_stats

            def dbg(st):
                sat, vio, und = stats_fn(st)
                assigned = sum(v is not None for v in st.assignment.values())
                sc = score_fn(st)
                print(f"    assigned={assigned}/{n} sat={sat} vio={vio} und={und} score={sc}")
                print(f"    assignment={st.assignment}")

            return (lambda txt: parse_fn(txt, n_vars=n)), score_fn, dbg

        # if no task
        return None, None, None


    def _debug_parse_and_print(self, ids_1d, tag: str, t: int):
        txt = self.tokenizer.decode(
            ids_1d.tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        parse_fn, score_fn, dbg_fn = self._get_task_fns()
        task = self._task_name()

        if parse_fn is None or score_fn is None:
            print(f"  [debug {tag}] task={task} t={t+1} (no parser/score wired)")
            return None, None

        st = parse_fn(txt)
        sc = float(score_fn(st))
        stage = tag
        print(f"  [debug {stage}] task={task} t={t+1} score={sc}")

        if dbg_fn is not None:
            dbg_fn(st)

        return st, sc


    def _bon_select_x0_sudoku(
        self,
        xt: torch.Tensor,
        logprobs: torch.Tensor,
        maskable_mask: torch.Tensor,
        k: int,
        do_print: bool,
        debug_idx: int,
        t: int,
    ):
        """
        Build x0 by drawing K candidates for the *currently masked* positions and selecting the one with best sudoku_violation_score. lower score is better.
        """
        parse_sudoku = import_module("tasks.sudoku.parse").parse_sudoku
        sudoku_violation_count = import_module("tasks.sudoku.score").sudoku_violation_count
        sudoku_violation_score = import_module("tasks.sudoku.score").sudoku_violation_score

        B, N, V = logprobs.shape
        probs = torch.exp(logprobs[:, :, :V])  # [B, N, V]

        x0_best = xt.clone()
        x0_best_scores = torch.zeros((B, N), device=xt.device, dtype=logprobs.dtype)

        # Checks if empty to avoid
        for b in range(B):
            pos_mask = maskable_mask[b]
            if pos_mask.sum().item() == 0:
                x0_best_scores[b] = logprobs[b].max(-1).values
                continue

            cand_x0_list = []
            cand_score_list = []
            cand_viol_list = []

            for i in range(k):
                sampled = torch.multinomial(probs[b], num_samples=1).squeeze(-1) 
                cand = xt[b].clone()
                cand[pos_mask] = sampled[pos_mask]
                cand_x0_list.append(cand)

                txt = self.tokenizer.decode(
                    cand.tolist(),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                st = parse_sudoku(txt)

                viol = sudoku_violation_count(st)
                sc = float(sudoku_violation_score(st)) 

                cand_viol_list.append(viol)
                cand_score_list.append(sc)

            # pick the lowest score (the best) 
            best_i = int(np.argmin(cand_score_list))
            best = cand_x0_list[best_i]
            x0_best[b] = best

            chosen_lp = logprobs[b].gather(-1, best.unsqueeze(-1)).squeeze(-1)
            x0_best_scores[b] = chosen_lp

            if do_print and b == debug_idx:
                print(f"  [BoN] t={t+1} k={k} (showing {k} candidates for batch idx {debug_idx})")
                for i in range(k):
                    txt_i = self.tokenizer.decode(
                        cand_x0_list[i].tolist(),
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    st_i = parse_sudoku(txt_i)
                    print(f"    cand[{i:02d}] viol={cand_viol_list[i]:3d} score={cand_score_list[i]:6.1f} grid={st_i.grid}")
                print(f"    => chose cand[{best_i:02d}] (min score)")

        return x0_best, x0_best_scores


    def _bon_select_x0_sat(
        self,
        xt: torch.Tensor,
        logprobs: torch.Tensor,
        maskable_mask: torch.Tensor,
        k: int,
        do_print: bool,
        debug_idx: int,
        t: int,
    ):
        parse_sat = import_module("tasks.sat.parse").parse_sat
        score_mod = import_module("tasks.sat.score")
        score_fn = score_mod.sat_violation_score
        stats_fn = score_mod.sat_clause_stats

        n = int(getattr(self.diff_args, "sat_n_vars", 7))

        B, N, V = logprobs.shape
        probs = torch.exp(logprobs)

        x0_best = xt.clone()
        x0_best_scores = torch.zeros((B, N), device=xt.device, dtype=logprobs.dtype)

        for b in range(B):
            pos_mask = maskable_mask[b]
            if pos_mask.sum().item() == 0:
                x0_best_scores[b] = logprobs[b].max(-1).values
                continue

            cand_x0_list = []
            cand_scores = []
            cand_stats = []

            for i in range(k):
                sampled = torch.multinomial(probs[b], num_samples=1).squeeze(-1)
                cand = xt[b].clone()
                cand[pos_mask] = sampled[pos_mask]
                cand_x0_list.append(cand)

                txt = self.tokenizer.decode(cand.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
                st = parse_sat(txt, n_vars=n)
                sc = int(score_fn(st))     
                cand_scores.append(sc)
                cand_stats.append(stats_fn(st))

            min_v = min(cand_scores)
            best_idxs = [i for i, v in enumerate(cand_scores) if v == min_v]

            if len(best_idxs) == 1:
                best_i = best_idxs[0]
            else:
                # tie-break: maximize total token logprob under current model
                totals = []
                for i in best_idxs:
                    cand = cand_x0_list[i]
                    lp = logprobs[b].gather(-1, cand.unsqueeze(-1)).squeeze(-1)
                    totals.append(float(lp.sum().item()))
                best_i = best_idxs[int(np.argmax(totals))]
            best = cand_x0_list[best_i]
            x0_best[b] = best
            x0_best_scores[b] = logprobs[b].gather(-1, best.unsqueeze(-1)).squeeze(-1)

            if do_print and b == debug_idx:
                print(f"  [BoN-sat] t={t+1} k={k} n_vars={n} (showing {k} candidates for batch idx {debug_idx})")
                for i in range(k):
                    sat_cnt, vio_cnt, und_cnt = cand_stats[i]
                    print(f"    cand[{i:02d}] violations={cand_scores[i]} (sat={sat_cnt} vio={vio_cnt} und={und_cnt})")
                print(f"    => chose cand[{best_i:02d}] (min violations={cand_scores[best_i]})")

        return x0_best, x0_best_scores

    
    # Local Search (LS) helpers
    def _score_ids_task(self, ids_1d: torch.Tensor) -> float:
        txt = self.tokenizer.decode(
            ids_1d.tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        parse_fn, score_fn, _ = self._get_task_fns()
        if parse_fn is None or score_fn is None:
            return float("inf")
        st = parse_fn(txt)
        return float(score_fn(st))

    def _allowed_ls_token_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Disallow: mask/pad + any tokenizer special ids.
        """
        bad = set(getattr(self.tokenizer, "all_special_ids", []))
        bad.add(self.tokenizer.mask_token_id)
        bad.add(self.tokenizer.pad_token_id)

        # vectorized membership test (K is small)
        bad_list = torch.tensor(sorted(list(bad)), device=token_ids.device, dtype=token_ids.dtype)
        # token is bad if equal to any special id
        is_bad = (token_ids.unsqueeze(-1) == bad_list.unsqueeze(0)).any(dim=-1)
        return ~is_bad

    def _local_search_x0(
        self,
        x0: torch.Tensor,                
        logprobs: torch.Tensor,           
        init_maskable_mask: torch.Tensor, 
        steps: int,
        topk: int,
        do_print: bool,
        debug_idx: int,
        t: int,
    ) -> Tuple[torch.Tensor, Dict[str, List[Union[int, float, bool]]]]:
        """
        Greedy 1-flip local search: Each LS step: scan positions; try single-token replacements from top-k logprobs at that position.
        """
        if steps <= 0:
            batch_size = x0.size(0)
            zero_stats = {
                "sample_improved": [False] * batch_size,
                "accepted_moves": [0] * batch_size,
                "score_drop": [0.0] * batch_size,
                "start_score": [0.0] * batch_size,
                "final_score": [0.0] * batch_size,
            }
            return x0, zero_stats

        B, N = x0.shape
        V = logprobs.size(-1)

        x0_out = x0.clone()
        batch_stats = {
            "sample_improved": [],
            "accepted_moves": [],
            "score_drop": [],
            "start_score": [],
            "final_score": [],
        }

        for b in range(B):
            cur = x0_out[b].clone()
            cur_score = self._score_ids_task(cur)
            start_score = float(cur_score)
            accepted_moves = 0

            if do_print and b == debug_idx:
                print(f"  [LS] t={t+1} start_score={cur_score:.4f} steps={steps} topk={topk}")

            # positions we are allowed to edit
            pos_mask = init_maskable_mask[b]  

            for s in range(steps):
                best_score = cur_score
                best_pos = None
                best_tok = None

                # Greedy best-improvement over all 1-token neighbors
                for pos in torch.nonzero(pos_mask, as_tuple=False).squeeze(-1).tolist():
                    cur_tok = int(cur[pos].item())

                    k_eff = min(topk, V)
                    cand_toks = torch.topk(logprobs[b, pos, :], k=k_eff, dim=-1).indices  

                    # filter disallowed + same-as-current
                    allowed = self._allowed_ls_token_mask(cand_toks)
                    cand_toks = cand_toks[allowed]
                    if cand_toks.numel() == 0:
                        continue
                    cand_toks = cand_toks[cand_toks != cur_tok]
                    if cand_toks.numel() == 0:
                        continue

                    # try each candidate token
                    for tok in cand_toks.tolist():
                        cand = cur.clone()
                        cand[pos] = tok
                        sc = self._score_ids_task(cand)

                        if sc < best_score:
                            best_score = sc
                            best_pos = pos
                            best_tok = tok

                # no improvement -> stop early
                if best_pos is None:
                    if do_print and b == debug_idx:
                        print(f"  [LS] step {s+1}/{steps}: no improving move, stop.")
                    break

                # apply best move
                cur[best_pos] = best_tok
                cur_score = best_score
                accepted_moves += 1

                if do_print and b == debug_idx:
                    print(f"  [LS] step {s+1}/{steps}: improved score={cur_score:.4f} at pos={best_pos} tok={best_tok}")

            x0_out[b] = cur
            final_score = float(cur_score)
            batch_stats["sample_improved"].append(accepted_moves > 0)
            batch_stats["accepted_moves"].append(accepted_moves)
            batch_stats["score_drop"].append(start_score - final_score)
            batch_stats["start_score"].append(start_score)
            batch_stats["final_score"].append(final_score)

            if do_print and b == debug_idx:
                print(f"  [LS] t={t+1} final_score={cur_score:.4f}")

        return x0_out, batch_stats


def topk_masking(scores, cutoff_len, stochastic=False, temp=1.0):
    """
    scores: [b, n]
    cutoff_len: [b, 1]
    stochastic: bool, whether to add noise to select top_k or not
    returns:
        mask: [b, n], with 1 if the token is in top-k lowest scores, 0 otherwise
    """
    if stochastic:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
        _scores = scores + temp * gumbel_noise
    else:
        _scores = scores
    sorted_index = _scores.sort(-1)[0]
    cutoff = sorted_index.gather(dim=-1, index=cutoff_len) # + 1e-10
    # cutoff_len = k -> select k + 1 tokens
    masking = _scores < cutoff
    return masking


def topk_decoding(
        x0, 
        x0_scores,
        decoding_strategy,
        init_maskable_mask, 
        t,
        max_step,
        noise
    ):
        # decoding_strategy needs to take the form of "<topk_mode>-<schedule>"
        topk_mode, schedule = decoding_strategy.split("-")

        # select rate% not confident tokens, ~1 -> 0
        if schedule == "linear":
            rate = t / max_step
        elif schedule == "cosine":
            rate = np.cos((max_step-t) / max_step * np.pi * 0.5)
        else:
            raise NotImplementedError
        
        # compute the cutoff length for denoising top-k positions
        cutoff_len = (init_maskable_mask.sum(1, keepdim=True) * rate).long()
        # set the scores of unmaskable symbols to a large value so that they will never be selected
        _scores_for_topk = x0_scores.masked_fill(~init_maskable_mask, 1000.0)

        if topk_mode.startswith("stochastic"):
            noise_scale = float(topk_mode.replace("stochastic", ""))
            lowest_k_mask = topk_masking(_scores_for_topk, cutoff_len, stochastic=True, temp=noise_scale * rate)
        elif topk_mode == "deterministic":
            lowest_k_mask = topk_masking(_scores_for_topk, cutoff_len, stochastic=False)
        else:
            raise NotImplementedError

        ### recovered tokens can also be remasked based on current scores
        masked_to_noise = lowest_k_mask
        if isinstance(noise, torch.Tensor):
            xt = x0.masked_scatter(masked_to_noise, noise[masked_to_noise])
        elif isinstance(noise, (int, float)):
            xt = x0.masked_fill(masked_to_noise, noise)
        else:
            raise NotImplementedError("noise should be either a tensor or a scalar")

        return xt
