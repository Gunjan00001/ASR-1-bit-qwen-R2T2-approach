"""Trainer CLI for quantized (ternary / near-binary) Qwen3-ASR fine-tuning.

This file is intentionally the *orchestrator only*: argument parsing, the
phase order, and the training loop. The pieces it drives live in focused
modules so each one can be read (and tested) on its own::

    src/asr1bit/train/checkpoints.py   save/load/select checkpoints
    src/asr1bit/train/dataset.py       ordinary transcription examples + batching
    src/asr1bit/train/aligned.py       forced-aligner streaming targets (the fix)
    src/asr1bit/train/onpolicy.py      rollouts, distillation, degenerate filtering
    src/asr1bit/train/inloop_eval.py   cheap in-training evaluations (guardrails)
    src/asr1bit/train/schedules.py     warmup + cosine LR
    src/asr1bit/train/qat.py           the loss, labels and distillation terms
    src/asr1bit/train/samples.py       the streaming-sample record + mixing
    src/asr1bit/train/gold.py          aligning the transcript against what was said
    src/asr1bit/train/filters.py       degenerate-output detection (the DAgger guard)
    src/asr1bit/train/rollout.py       batched replay of the official streaming algorithm
    src/asr1bit/train/examples.py      on-policy + distilled example builders

Run phases (each marked in ``main`` with a comment):

    1. read config + dump the environment (reproducibility)
    2. load the model, optionally a frozen fp16 teacher (the KL "anchor")
    3. evaluate the untouched model  -> the ruler for everything after
    4. replace chosen projections with quantized layers (the policy)
    5. build the batch: ordinary samples + (optional) streaming samples
    6. train: clip, step, log, save, and run the cheap in-loop checks
    7. final save + end-of-run evaluation, all recorded into one JSON

Stabilized debug configuration (see docs/LAB_NOTES.md):
- only BitLinear shadows are trainable (frozen QAT setup, not a fallback),
- fp32 master weights + fp32 AdamW by default (8-bit Adam behind a flag),
- no autocast, gradient checkpointing OFF, activation quant OFF by default,
- constant alpha=1.0 by default (alpha ramp behind a flag),
- per-layer gradient norms logged and finiteness asserted before every step.

Enable the risky features one at a time via flags to find which one breaks
training. Streaming/vLLM eval is deferred to scripts/eval_streaming.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from asr1bit.data.load import iter_librispeech
from asr1bit.qwen import backends
from asr1bit.replace import apply_layer_policy, apply_mixed_precision
from asr1bit.train.aligned import build_aligned_examples
from asr1bit.train.checkpoints import (
    load_checkpoint,
    save_checkpoint,
    step_checkpoint_path,
)
from asr1bit.train.cotrain import cotrain_alpha
from asr1bit.train.dataset import build_examples, collate, load_train_utterances
from asr1bit.train.inloop_eval import (
    evaluate,
    evaluate_precisions,
    evaluate_streaming,
    set_precision,
)
from asr1bit.train.model_prep import patch_outer_forward
from asr1bit.train.onpolicy import (
    collect_op_examples,
)
from asr1bit.train.outliers import outlier_row_count, select_outlier_rows
from asr1bit.train.qat import (
    apply_stochastic_precision,
    build_optimizer,
    check_finite_grads,
    distillation_loss,
    freeze_non_bitlinear,
    grad_norms,
    int4_code_stats,
    progressive_alpha,
    quantization_delay_alpha,
    reinitialize_int4_scales,
    reinitialize_ternary_scales,
    resolve_quantization_delay,
    scale_stats,
    set_activation_quant,
    set_qat_alpha,
    unfreeze_named_parameters,
    validate_quant_scales,
)
from asr1bit.train.qec import QECController
from asr1bit.train.samples import interleave_with_ratio, mix_prefix_examples, select_evenly
from asr1bit.train.schedules import build_lr_lambda
from asr1bit.train.state_distill import (
    HiddenStateCapture,
    combine_losses,
    decoder_layer,
    resolve_layer,
    streaming_state_loss,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    p.add_argument("--policy", default="decoder_attn")
    p.add_argument(
        "--fp16-layers-file", default=None,
        help="JSON list (or one-per-line text) of decoder projection names kept "
             "at full precision while every other decoder projection is "
             "quantized. The mixed model is the only representation change.",
    )
    p.add_argument("--bit-width", type=float, default=1.0)
    p.add_argument("--group-size", type=int, default=0, help="0 = per-tensor")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--train-n", type=int, default=64)
    p.add_argument("--eval-n", type=int, default=100, help="Fixed eval set; same for floor and every checkpoint.")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--optimizer", choices=["adamw", "adam8bit"], default="adamw")
    p.add_argument("--grad-checkpointing", type=int, default=0)
    p.add_argument("--activation-quant", type=int, default=0)
    p.add_argument("--autocast", type=int, default=0)
    p.add_argument(
        "--alpha-mode", choices=["constant", "delay", "ramp"], default="delay",
        help="delay = fp warmup then constant alpha=1 (safe); ramp = blended (unsafe, see LAB_NOTES).",
    )
    p.add_argument("--alpha-warmup-frac", type=float, default=0.3, help="Delay fraction before alpha=1.")
    p.add_argument(
        "--alpha-delay-steps", type=int, default=None,
        help="Absolute fp-only delay in steps; overrides --alpha-warmup-frac. "
             "The b12 recipe's 2%% fraction is exactly 40 steps at 2 000 total.",
    )
    p.add_argument(
        "--ternary-offset", type=int, default=0,
        help="R5a: 1 = asymmetric ternary, dequantize gamma*q + mu with the "
             "per-group mean mu (PT2-LLM-style). 0 = the symmetric baseline.",
    )
    p.add_argument(
        "--ternary-init", choices=("meanabs", "iterative"), default="meanabs",
        help="R5b: starting ternary grid. 'iterative' solves the least-squares "
             "step by alternating assignment/update instead of one-shot mean|W|.",
    )
    p.add_argument(
        "--lora-rank", type=int, default=0,
        help="R24: add a zero-initialized LoRA branch of this rank to every "
             "BitLinear (0 = off). Adapters are trainable and saved in "
             "checkpoints; evaluation must pass the same --lora-rank.",
    )
    p.add_argument(
        "--outlier-frac", type=float, default=0.0,
        help="R11: keep the top-frac output rows (by L2 norm) of every BitLinear "
             "at full precision (0 = off). Mask is selected from the loaded "
             "weights at init and persisted in checkpoints.",
    )
    p.add_argument(
        "--stochastic-precision-final", type=float, default=None,
        help="R19: if set, anneal --stochastic-precision linearly to this value "
             "over the run (e.g. 0.0 to settle at full-precision-free end).",
    )
    p.add_argument(
        "--stochastic-precision", type=float, default=0.0,
        help="R12: per-layer, per-step probability of keeping a BitLinear at "
             "full precision (0 = off). Independent of the every-Nth co-training "
             "schedule and of stochastic rounding.",
    )
    p.add_argument(
        "--unfreeze-patterns", default="",
        help="R14: comma-separated substrings of non-BitLinear parameter names to "
             "unfreeze during QAT (default '' = all frozen, the b12 behavior). "
             "E.g. 'embed_tokens,lm_head,norm'.",
    )
    p.add_argument("--distill-weight", type=float, default=0.0,
                   help="Weight of self-distillation KL (teacher = same shadows at alpha=0).")
    p.add_argument("--distill-temp", type=float, default=2.0, help="Distillation temperature.")
    p.add_argument(
        "--state-distill-weight", type=float, default=0.0,
        help="Weight of the per-chunk hidden-state MSE term (0 = disabled, the "
             "existing path; requires --frozen-teacher 1).",
    )
    p.add_argument(
        "--state-distill-layer", type=int, default=-1,
        help="Decoder layer whose hidden states are matched (-1 = middle layer).",
    )
    p.add_argument(
        "--state-distill-normalize", type=int, default=1,
        help="1 = LayerNorm both states before MSE (scale-free; recommended).",
    )
    p.add_argument(
        "--qec-weight", type=float, default=0.0,
        help="Weight of the output-aware quantization-error compensation term "
             "(0 = disabled; training-only, adds no parameters and does not "
             "change the deployed ternary model).",
    )
    p.add_argument("--qec-stride", type=int, default=1,
                   help="Apply QEC to every N-th BitLinear (1 = all layers).")
    p.add_argument("--qec-eps", type=float, default=1e-6,
                   help="Denominator floor for the relative output error.")
    p.add_argument(
        "--cotrain-fp-every", type=int, default=0,
        help="Every N-th step after the quantization delay runs at alpha=0 "
             "(full precision) while the rest run at the scheduled ternary "
             "alpha. 0 = disabled; the deployed model remains ternary.",
    )
    p.add_argument("--frozen-teacher", type=int, default=0,
                   help="1 = distillation teacher is a frozen fp copy of the pretrained model.")
    p.add_argument("--log-grad-norms", type=int, default=1)
    p.add_argument(
        "--abort-max-grad", type=float, default=0.0,
        help="Abort after --abort-after consecutive steps with max grad above "
             "this value (0 = disabled). Use 1000 for the stability pilot.",
    )
    p.add_argument("--abort-after", type=int, default=2,
                   help="Consecutive over-threshold gradient records before abort.")
    p.add_argument("--zero-shot", type=int, default=0, help="Evaluate alpha=1 without training")
    p.add_argument("--eval-every", type=int, default=0, help="WER eval interval during training (0=off)")
    p.add_argument("--eval-both", type=int, default=1, help="1 = score binary and ternary at evals; 0 = training precision only.")
    p.add_argument("--eval-fp16", type=int, default=0, help="1 = also score the alpha=0 readout at periodic evals (shadow drift).")
    p.add_argument("--learnable-scale", type=int, default=0,
                   help="BitNet b1.58-style learnable per-tensor/group dequantization gain.")
    p.add_argument("--lr-schedule", choices=["const", "cosine"], default="const")
    p.add_argument(
        "--lazy-collate", type=int, default=0,
        help="1 = tokenize/featurize batches on the fly (no upfront precompute of all batches).",
    )
    p.add_argument(
        "--train-cache", default=None,
        help="Utterance .pt cache from scripts/build_qat_cache.py (fast multi-epoch QAT).",
    )
    p.add_argument("--save-dir", default=None, help="Directory for shadow checkpoints.")
    p.add_argument("--save-every", type=int, default=0, help="Checkpoint interval in steps (0=only at end).")
    p.add_argument(
        "--run-tag", default=None,
        help="Short suffix for the results JSON, e.g. '4bit_pilot'; prevents a "
             "pilot from overwriting the control's established result file.",
    )
    p.add_argument("--quant-stochastic", type=int, default=0,
                   help="1 = unbiased stochastic rounding of the quantized weights during training "
                        "(the 'stochastic precision' lever); evals always round deterministically. "
                        "CAVEAT: the first controlled A/B (1.7B recovery, 2026-10-16) measured it "
                        "costing ~3.4 WER at step 500 (24.15 vs 20.76 without) - do not enable "
                        "without a measured reason (docs/LAB_NOTES.md).")
    p.add_argument("--keep-step-checkpoints", type=int, default=0,
                   help="Also write step-numbered checkpoints every N steps (0=off) so the best "
                        "state stays selectable (a last.pt-only run loses earlier states).")
    p.add_argument("--resume", default=None, help="Checkpoint path to resume shadows from (same run; advances step counter).")
    p.add_argument(
        "--init-from", default=None,
        help="Checkpoint path to initialize shadows from for a NEW phase (step counter starts at 0).",
    )
    p.add_argument(
        "--prefix-sft-fracs", default=None,
        help="Comma-separated transcript fractions for prefix-continuation samples "
             "(streaming robustness), e.g. '0.0,0.5,0.8,0.95'.",
    )
    p.add_argument(
        "--silence-samples-sec", type=float, default=None,
        help="Also add a near-empty-audio sample per utterance (truncated to this many "
             "seconds, empty target) so the model learns to emit EOS on warm-up chunks.",
    )
    p.add_argument(
        "--op-rollout", type=int, default=0,
        help="1 = on-policy streaming SFT: replay the official streaming algorithm with "
             "the current model, train on continuations of its own prefixes, and mix "
             "them with the standard samples (Stage 4).",
    )
    p.add_argument("--op-rollout-n", type=int, default=600, help="Utterances for the on-policy rollout.")
    p.add_argument("--op-distill", type=int, default=0,
                   help="1 = streaming-state distillation: the frozen pretrained teacher drives the "
                        "rollout and the student clones its continuations (requires --frozen-teacher 1).")
    p.add_argument("--op-batch-size", type=int, default=6, help="Utterances decoded per rollout call.")
    p.add_argument("--op-max-new-tokens", type=int, default=32,
                   help="Per-chunk generation cap during the rollout (match the streaming eval).")
    p.add_argument("--op-chunk-ms", type=int, default=320, help="Chunk length of the on-policy rollout.")
    p.add_argument("--op-chunk-stride", type=int, default=3, help="Keep every Nth mid-stream chunk state.")
    p.add_argument("--op-max-rounds", type=int, default=16,
                   help="Cap rollout rounds per utterance (bounds the O(n^2) re-feed; 0 = no cap).")
    p.add_argument(
        "--prefix-rollout-n", type=int, default=0,
        help="R13: number of utterances to roll out with the student so a share "
             "of the aligned pool are the student's own prefix states (0 = off).",
    )
    p.add_argument(
        "--prefix-mix-frac", type=float, default=0.1,
        help="R13: share of the aligned op pool replaced by student-prefix "
             "rollout examples (used only when --prefix-rollout-n > 0).",
    )
    p.add_argument("--op-max-samples", type=int, default=2400,
                   help="Cap on the on-policy example pool. NOTE: this also caps the "
                        "*aligned* example pool (the aligned builder shares the pool), so "
                        "raising --aligned-n alone cannot exceed this default - set both "
                        "(2026-10-18: an intended 6000-aligned run pooled exactly 2400 "
                        "until this flag was raised too).")
    p.add_argument("--op-mix-frac", type=float, default=0.5,
                   help="Target share of on-policy samples in the training mix.")
    p.add_argument("--op-refresh-every", type=int, default=0,
                   help="Re-run the rollout every N steps with the current model (0 = once).")
    p.add_argument("--op-warmup-eos", type=int, default=1,
                   help="1 = warm-up chunks (no prefix) train an immediate EOS.")
    p.add_argument("--op-filter-degenerate", type=int, default=1,
                   help="1 = drop on-policy states whose own text is already a repetition loop "
                        "(guards against DAgger poisoning; distillation ignores this flag).")
    p.add_argument("--stream-eval-every", type=int, default=0,
                   help="Run the official-algorithm streaming eval on a small eval slice every N "
                        "steps (0 = off). The offline eval cannot see streaming regressions.")
    p.add_argument("--stream-eval-n", type=int, default=10,
                   help="Utterances in the in-training streaming eval (kept small: it is slow).")
    p.add_argument("--aligned-targets", type=int, default=0,
                   help="1 = build streaming SFT samples from forced-aligner word timestamps "
                        "(T4.3): each chunk's target is exactly the words whose end time falls "
                        "inside it (+ lookahead). Mixed with the standard samples via --op-mix-frac.")
    p.add_argument("--aligned-n", type=int, default=800,
                   help="Train utterances to align for --aligned-targets (aligning is cheap).")
    p.add_argument("--aligned-lookahead-ms", type=int, default=0,
                   help="Extra audio the aligned target may include (0 = strictly causal).")
    p.add_argument("--aligned-stop-stride", type=int, default=2,
                   help="Keep every N-th empty-target (stop) aligned sample (half of all chunks "
                        "have no new words; stride 1 keeps them all).")
    p.add_argument("--out", default="artifacts/stage1")
    p.add_argument(
        "--seed", type=int, default=0,
        help="Seed for python/numpy/torch (default 0). The recipe is deterministic "
             "without it; the flag makes matched-seed comparisons explicit.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.op_rollout and not args.lazy_collate:
        print("--op-rollout enables --lazy-collate (the mix changes across refreshes)", flush=True)
        args.lazy_collate = 1
    group_size = args.group_size or None
    fp16_layers = None
    if args.fp16_layers_file:
        path = Path(args.fp16_layers_file)
        if path.suffix == ".json":
            fp16_layers = json.loads(path.read_text(encoding="utf-8"))
        else:
            fp16_layers = [
                line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if not fp16_layers:
            raise ValueError(f"empty fp16 layer list: {path}")
        print(f"mixed precision: {len(fp16_layers)} fp16 layers from {path}", flush=True)
# Freeze the exact configuration into the results: every number a run
# produces must be traceable to the flags that produced it.
    config_record = vars(args) | {"group_size": group_size, "fp16_layers": fp16_layers}
    print("=== environment ===")
    print(json.dumps(backends.environment_report(), indent=2), flush=True)
    print("=== config ===")
    print(json.dumps(config_record, indent=2), flush=True)

# Load the ASR model through our portable backend (transformers rather than
# vLLM: the cluster's driver predates what vLLM needs).
    wrapper = backends.load_model(
        args.model, backend="transformers", dtype=torch.float32, device="cuda:0",
        max_new_tokens=args.max_new_tokens,
    )
    model = wrapper.model
    processor = wrapper.processor
    patch_outer_forward(model)

    teacher = None
    teacher_wrapper = None
# Optional frozen fp16 teacher (the 'anchor'). Its KL term is what stops a
# quantized model from drifting into a bad basin and never coming back - the
# exact failure the 1.7B retry hit before the anchor was added.
    if args.frozen_teacher:
        if not args.distill_weight:
            raise ValueError("--frozen-teacher requires --distill-weight > 0")
        teacher_wrapper = backends.load_model(
            args.model, backend="transformers", dtype=torch.float32, device="cuda:0",
            max_new_tokens=8,
        )
        teacher = teacher_wrapper.model
        patch_outer_forward(teacher)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        print("frozen teacher loaded", flush=True)

    state_layer = None
    if args.state_distill_weight > 0:
        if teacher is None:
            raise ValueError(
                "--state-distill-weight > 0 requires --frozen-teacher 1 "
                "(the state target must be the frozen full-precision teacher)"
            )
        state_layer = resolve_layer(model, args.state_distill_layer)
        teacher_layer = resolve_layer(teacher, args.state_distill_layer)
        if state_layer != teacher_layer:
            raise ValueError(
                f"student/teacher layer mismatch: {state_layer} vs {teacher_layer}"
            )
        print(
            f"streaming-state distillation: layer {state_layer}, weight "
            f"{args.state_distill_weight}, normalize={bool(args.state_distill_normalize)}",
            flush=True,
        )

# Training data: a small cache while developing, the full 28.5k-utterance
# cache for production runs. Cached audio means the GPU never waits on I/O.
    train_utts = load_train_utterances(args)
    eval_utts = list(iter_librispeech("clean", "test", sample_n=args.eval_n, sample_seed=0))
    prefix_fracs = None
    if args.prefix_sft_fracs:
        prefix_fracs = tuple(float(x) for x in args.prefix_sft_fracs.split(",") if x.strip())
    train_examples = build_examples(
        train_utts, processor, prefix_fracs=prefix_fracs,
        silence_sec=args.silence_samples_sec,
    )
    print(f"train={len(train_examples)} eval={len(eval_utts)} prefix_fracs={prefix_fracs} "
          f"silence_sec={args.silence_samples_sec}", flush=True)

    results: dict = {"config": config_record, "eval_n": len(eval_utts), "frozen_teacher": teacher is not None}

    print("=== baseline (pretrained) ===", flush=True)
# Measure the model BEFORE any modification, on the same fixed utterances
# used later. This is the ruler for every comparison that follows.
    results["pretrained"] = evaluate(wrapper, eval_utts, args.eval_n)
    print(json.dumps(results["pretrained"]), flush=True)

    if fp16_layers:
        apply_mixed_precision(
            model,
            set(fp16_layers),
            bit_width=args.bit_width,
            group_size=group_size,
            learnable_scale=bool(args.learnable_scale),
            stochastic=bool(args.quant_stochastic),
            ternary_offset=bool(args.ternary_offset),
            ternary_init=args.ternary_init,
            lora_rank=args.lora_rank,
        )
    else:
        apply_layer_policy(
            model,
            args.policy,
            bit_width=args.bit_width,
            group_size=group_size,
            learnable_scale=bool(args.learnable_scale),
            stochastic=bool(args.quant_stochastic),
            ternary_offset=bool(args.ternary_offset),
            ternary_init=args.ternary_init,
            lora_rank=args.lora_rank,
        )
# Replace the chosen projections with quantized layers. The policy decides
# *which* matrices (attention only / +FFN / all), the bit width decides how
# aggressive the quantization is.
    model.to("cuda:0")
    results["bitlinear_replaced"] = getattr(model, "bitlinear_replaced", 0)
    results["fp16_layers"] = fp16_layers

    # QAT-only: freeze everything except BitLinear shadows and learnable scales.
    trainable = freeze_non_bitlinear(model)
    if args.unfreeze_patterns:
        added = unfreeze_named_parameters(
            model, [p.strip() for p in args.unfreeze_patterns.split(",") if p.strip()]
        )
        print(
            f"R14 unfroze {added} non-BitLinear parameters matching "
            f"{args.unfreeze_patterns!r}",
            flush=True,
        )
    set_activation_quant(model, bool(args.activation_quant))
    qec = None
    if args.qec_weight > 0:
        qec = QECController(model, stride=args.qec_stride, eps=args.qec_eps)
        print(
            f"QEC enabled: weight={args.qec_weight}, stride={args.qec_stride}, "
            f"eps={args.qec_eps}",
            flush=True,
        )
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
# Count what we are about to train. Frozen modules must not require grad, or
# the optimizer silently allocates buffers for them and the run OOMs.
    results["trainable_params"] = trainable
    print(f"replaced={results['bitlinear_replaced']} trainable={trainable}", flush=True)

    if args.zero_shot:
        print("=== zero-shot naive (no training, alpha=1) ===", flush=True)
        set_precision(model, 1.0, 0.0)
        results["fp16"] = evaluate(wrapper, eval_utts, args.eval_n)
        prec = evaluate_precisions(wrapper, model, eval_utts, args.eval_n)
        results["binary"] = prec["binary"]
        results["ternary"] = prec["ternary"]
        print(json.dumps({k: results[k] for k in ("pretrained", "fp16", "binary", "ternary")}, indent=2), flush=True)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"zeroshot_{args.policy}_g{group_size}"
        (out_dir / f"stage1_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("wrote", out_dir / f"stage1_{tag}.json", flush=True)
        return 0

# Optimizer + LR schedule (warmup then cosine). adam8bit trades a little
# precision for ~4x less optimizer memory; fp32 AdamW is the conservative
# choice for the 1.7B, where a bad update can be permanent.
    optimizer = build_optimizer(model, lr=args.lr, use_8bit=(args.optimizer == "adam8bit"))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=build_lr_lambda(args))
    scaler = torch.amp.GradScaler("cuda") if args.autocast else None

    batches = None
    if not args.lazy_collate:
        batches = [collate(train_examples[i : i + args.batch_size], processor)
                   for i in range(0, len(train_examples), args.batch_size)]
    alpha_warmup = resolve_quantization_delay(
        args.steps, args.alpha_warmup_frac, args.alpha_delay_steps
    )
    print(f"quantization delay: {alpha_warmup} fp-only steps", flush=True)
    grad_abort_count = 0
    history = []
    start_step = 0
# Two ways to continue: init_from starts a fresh phase with a new schedule
# (the recipe's 'warm start'); resume also restores optimizer + scheduler
# state and continues the same schedule.
    if args.init_from:
        loaded = load_checkpoint(args.init_from, model)
        print(f"initialized shadows from {args.init_from} (checkpoint step {loaded}); new phase starts at 0", flush=True)
    if args.resume:
        start_step = load_checkpoint(args.resume, model)
        # Advance the LR schedule to the resumed position; otherwise the cosine
        # restarts and applies a fresh high LR to a converged checkpoint.
        if start_step > 0:
            scheduler.last_epoch = start_step
            print(f"lr schedule advanced to step {start_step}", flush=True)
    if args.bit_width in (4.0, "4bit", "int4") and args.learnable_scale:
        reset = reinitialize_int4_scales(model)
        print(f"reinitialized int4 scales on {reset} layers from loaded weights", flush=True)
    # R5b: the checkpoint restores weight_scale, so the chosen grid
    # initialization must be refit on the loaded shadows (init paths only).
    if args.init_from and args.ternary_init == "iterative":
        reset = reinitialize_ternary_scales(model)
        print(
            f"reinitialized iterative ternary scales on {reset} layers "
            f"from loaded weights",
            flush=True,
        )

    if args.outlier_frac > 0 and outlier_row_count(model) == 0:
        outlier_report = select_outlier_rows(model, args.outlier_frac)
        print(f"outlier protection: {outlier_report}", flush=True)
    elif args.outlier_frac > 0:
        print(
            f"outlier protection: restored {outlier_row_count(model)} protected "
            f"rows from checkpoint",
            flush=True,
        )

    standard_examples = train_examples
    op_utterances: list = []
    op_examples: list[dict] = []
# Assemble the training batch. The aligned-targets path builds streaming
# examples from forced-aligner timestamps and interleaves them with ordinary
# transcription samples so content quality does not regress.
    if args.aligned_targets:
        # The aligned pool has its own size: load a separate corpus slice with
        # `--aligned-n` as the cap. Using `train_utts` here silently capped a
        # 6 000-aligned run at `--train-n` (2 400) twice (2026-10-18, 2026-10-20).
        aligned_utts = load_train_utterances(args, limit=args.aligned_n)
        strip = len(aligned_utts)
        print(f"=== forced-aligner targets: aligning {strip} train utterances (T4.1) ===", flush=True)
        from qwen_asr import Qwen3ForcedAligner

        from asr1bit.data.align import DEFAULT_ALIGNER_MODEL
        from asr1bit.train.aligned_cache import WordsCache, utts_key

        # Cache the aligner's words (the expensive part) so retries and re-runs
        # with the same utterance set never pay it twice. Keyed by the exact
        # utterance set + aligner model, so a stale hit is impossible.
        # Autosave every 50 utts: the aligner pass is hours long and has been
        # lost to job kills before; a partial JSON resumes on the next launch.
        words_cache = WordsCache(
            utts_key(aligned_utts, DEFAULT_ALIGNER_MODEL), autosave_every=50
        )
        aligner = Qwen3ForcedAligner.from_pretrained(DEFAULT_ALIGNER_MODEL)
        align_started = time.perf_counter()

        def align_progress(done: int, total: int) -> None:
            print(f"aligned {done}/{total} utts ({time.perf_counter() - align_started:.0f}s)", flush=True)

        aligned = build_aligned_examples(
            aligned_utts,
            processor,
            aligner,
            chunk_ms=args.op_chunk_ms,
            lookahead_ms=args.aligned_lookahead_ms,
            stop_stride=args.aligned_stop_stride,
            progress=align_progress,
            words_cache=words_cache,
        )
        words_cache.save()
        del aligner
        torch.cuda.empty_cache()
        op_utterances = aligned_utts
        op_examples = select_evenly(aligned, args.op_max_samples)
        if args.prefix_rollout_n > 0:
            # R13 prefix-state supervision: mix in the student's own prefix
            # states from an on-policy rollout; the masked state loss and CE
            # then supervise those states too. Control is the aligned recipe
            # (state-distill F when --state-distill-weight 0.05 is set).
            prefix_utts = train_utts[: args.prefix_rollout_n]
            print(
                f"prefix-state rollout: {len(prefix_utts)} utts "
                f"(student prefixes, mix {args.prefix_mix_frac})",
                flush=True,
            )
            rollout_examples = collect_op_examples(
                args, wrapper, model, teacher_wrapper, prefix_utts
            )
            op_examples = mix_prefix_examples(
                op_examples, rollout_examples, args.prefix_mix_frac
            )
            print(
                f"prefix-state mix: {len(rollout_examples)} rollout examples -> "
                f"pool {len(op_examples)}",
                flush=True,
            )
        train_examples = interleave_with_ratio(standard_examples, op_examples, args.op_mix_frac)
        print(
            f"aligned targets: {len(aligned)} examples -> {len(op_examples)} pooled | "
            f"mix {len(train_examples)} ({len(standard_examples)} standard + {len(op_examples)} aligned)",
            flush=True,
        )
    elif args.op_rollout:
        op_utterances = train_utts[: args.op_rollout_n]
        mode = (
            "streaming-state distillation (teacher rollout)"
            if args.op_distill
            else "on-policy rollout"
        )
        print(
            f"=== {mode} ({len(op_utterances)} utts, {args.op_chunk_ms} ms chunks) ===",
            flush=True,
        )
        op_examples = collect_op_examples(args, wrapper, model, teacher_wrapper, op_utterances)
        train_examples = interleave_with_ratio(standard_examples, op_examples, args.op_mix_frac)
        print(
            f"{mode}: {len(op_examples)} examples | mix {len(train_examples)} "
            f"({len(standard_examples)} standard + {len(op_examples)} streaming)",
            flush=True,
        )

    print("=== QAT ===", flush=True)
    started = time.perf_counter()
# --- the training loop -------------------------------------------------
# Each iteration: build the batch (possibly with a fresh on-policy rollout),
# forward/backward, step the scheduler, and - at the requested cadence -
# run the cheap in-loop evaluations and write checkpoints.
    for step in range(start_step, args.steps):
        if args.alpha_mode == "ramp":
            alpha = progressive_alpha(step, alpha_warmup)
        elif args.alpha_mode == "delay":
            alpha = quantization_delay_alpha(step, alpha_warmup)
        else:
            alpha = 1.0
        if args.cotrain_fp_every > 0:
            alpha = cotrain_alpha(
                step, alpha, fp_every=args.cotrain_fp_every, start_step=alpha_warmup
            )
        set_qat_alpha(model, alpha)
        stoch_fp_layers = 0
        if args.stochastic_precision > 0:
            sp_now = args.stochastic_precision
            if args.stochastic_precision_final is not None:
                frac = step / max(1, args.steps - 1)
                sp_now = args.stochastic_precision + (
                    args.stochastic_precision_final - args.stochastic_precision
                ) * frac
            stoch_fp_layers = apply_stochastic_precision(model, sp_now, alpha)
        if batches is None:
            base = ((step - start_step) * args.batch_size) % len(train_examples)
            chunk = train_examples[base : base + args.batch_size]
            if len(chunk) < args.batch_size:  # wrap around the end of the epoch
                chunk = chunk + train_examples[: args.batch_size - len(chunk)]
            batch = collate(chunk, processor)
        else:
            batch = batches[step % len(batches)]
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        # The collator marks rows that are true streaming chunk states; the
        # state loss uses it and the model must not receive it as a kwarg.
        state_mask = batch.pop("state_mask", None)
        state_weight = float(args.state_distill_weight)
        if state_weight and step == 0:
            masks = state_mask.tolist() if state_mask is not None else None
            valid = int((batch["labels"] != -100).sum())
            streaming_valid = valid
            if state_mask is not None:
                streaming_valid = int(
                    ((batch["labels"] != -100) & (state_mask.reshape(-1, 1) != 0)).sum()
                )
            print(
                f"STATE batch: rows={tuple(batch['labels'].shape)} "
                f"state_mask={masks} label_positions={valid} "
                f"streaming_label_positions={streaming_valid}",
                flush=True,
            )
        optimizer.zero_grad()
        ce_value = None
        kl_value = None
        state_value = None
        qec_value = None
        if qec is not None:
            qec.reset()
        if args.distill_weight > 0 or state_weight > 0 or qec is not None:
            teacher_out = None
            teacher_hidden = None
            if args.distill_weight > 0 or state_weight > 0:
                if teacher is not None:
                    # Anchored distillation: frozen fp copy of the pretrained model.
                    if state_weight > 0:
                        capture = HiddenStateCapture(decoder_layer(teacher, state_layer))
                        with torch.no_grad(), capture:
                            teacher_out = teacher(**batch)
                        teacher_hidden = capture.value
                    else:
                        with torch.no_grad():
                            teacher_out = teacher(**batch)
                else:
                    # Self-distillation: the teacher is the same shadows at alpha=0.
                    set_qat_alpha(model, 0.0)
                    if state_weight > 0:
                        capture = HiddenStateCapture(decoder_layer(model, state_layer))
                        with torch.no_grad(), capture:
                            teacher_out = model(**batch)
                        teacher_hidden = capture.value
                    else:
                        with torch.no_grad():
                            teacher_out = model(**batch)
                    set_qat_alpha(model, alpha)
            if state_weight > 0:
                capture = HiddenStateCapture(decoder_layer(model, state_layer))
                with capture:
                    out = model(**batch)
                student_hidden = capture.value
            else:
                out = model(**batch)
            ce = out.loss if hasattr(out, "loss") else out[0]
            kl = None
            if args.distill_weight > 0:
                kl = distillation_loss(
                    out.logits, teacher_out.logits, batch["labels"],
                    temperature=args.distill_temp,
                )
                kl_value = float(kl.detach())
            state = None
            if state_weight > 0:
                state = streaming_state_loss(
                    student_hidden,
                    teacher_hidden,
                    batch["labels"],
                    batch.get("attention_mask"),
                    state_mask,
                    normalize=bool(args.state_distill_normalize),
                )
                state_value = float(state.detach())
            loss = combine_losses(
                ce,
                kl,
                state,
                distill_weight=args.distill_weight,
                state_weight=state_weight,
            )
            qec_loss = qec.loss() if qec is not None else None
            if qec_loss is not None:
                loss = loss + args.qec_weight * qec_loss
                qec_value = float(qec_loss.detach())
            ce_value = float(ce.detach())
            loss.backward()
            check_finite_grads(model)
            norms = grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        elif scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**batch)
                loss = out.loss if hasattr(out, "loss") else out[0]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            check_finite_grads(model)
            norms = grad_norms(model)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(**batch)
            loss = out.loss if hasattr(out, "loss") else out[0]
            loss.backward()
            check_finite_grads(model)
            norms = grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        validate_quant_scales(model)
        max_norm = max(norms.values()) if norms else 0.0
        if args.abort_max_grad > 0:
            if max_norm > args.abort_max_grad:
                grad_abort_count += 1
            else:
                grad_abort_count = 0
            if grad_abort_count >= max(1, args.abort_after):
                raise RuntimeError(
                    f"gradient safety abort at step {step + 1}: "
                    f"{max_norm:.1f} > {args.abort_max_grad:g} for "
                    f"{grad_abort_count} consecutive steps"
                )
        if step == 0 and args.log_grad_norms:
            top = sorted(norms.items(), key=lambda kv: -kv[1])[:5]
            print("top grad norms:", [(n.split(".")[-2] + "." + n.split(".")[-1], round(v, 4)) for n, v in top], flush=True)
        if step % 5 == 0 or step == args.steps - 1:
            record = {"step": step + 1, "alpha": alpha, "loss": float(loss.detach()),
                      "lr": scheduler.get_last_lr()[0], "max_grad_norm": max_norm}
            if ce_value is not None:
                record["ce"] = ce_value
                record["kl"] = kl_value
            if state_value is not None:
                record["state"] = state_value
                record["state_weight"] = state_weight
            if qec_value is not None:
                record["qec"] = qec_value
                record["qec_weight"] = args.qec_weight
            if args.cotrain_fp_every > 0:
                record["cotrain_fp"] = alpha == 0.0
            if args.stochastic_precision > 0:
                record["stoch_fp_layers"] = stoch_fp_layers
            record.update(scale_stats(model))
            history.append(record)
            print(json.dumps(record), flush=True)
        if (
            args.op_rollout
            and not args.aligned_targets
            and args.op_refresh_every
            and (step + 1) % args.op_refresh_every == 0
        ):
            print(f"=== streaming rollout refresh @ step {step + 1} ===", flush=True)
            op_examples = collect_op_examples(
                args, wrapper, model, teacher_wrapper, op_utterances, restore_alpha=alpha
            )
            train_examples = interleave_with_ratio(standard_examples, op_examples, args.op_mix_frac)
            print(
                "OPREFRESH "
                + json.dumps(
                    {"step": step + 1, "op_examples": len(op_examples), "mix": len(train_examples)}
                ),
                flush=True,
            )
        if args.stream_eval_every and (step + 1) % args.stream_eval_every == 0:
            model.eval()
            with torch.no_grad():
                stream = evaluate_streaming(
                    wrapper, model, eval_utts, args.stream_eval_n,
                    chunk_ms=args.op_chunk_ms,
                )
            model.train()
            set_precision(model, args.bit_width, alpha)
            ev = {
                "step": step + 1,
                "stream_wer": stream["wer"],
                "stream_cer": stream["cer"],
                "stream_n": stream["n"],
            }
            history.append(ev)
            print("STREAM " + json.dumps(ev), flush=True)
        if args.eval_every and (step + 1) % args.eval_every == 0:
            prec = evaluate_precisions(
                wrapper, model, eval_utts, args.eval_n,
                bit_width=args.bit_width, both=bool(args.eval_both),
                include_fp16=bool(args.eval_fp16),
            )
            ev = {"step": step + 1, "alpha": alpha,
                  "fp16_wer": prec["fp16"]["wer"] if "fp16" in prec else None,
                  "binary_wer": prec["binary"]["wer"] if "binary" in prec else None,
                  "ternary_wer": prec["ternary"]["wer"] if "ternary" in prec else None,
                  # non-ternary widths (e.g. 2-bit) are recorded under their own
                  # key by evaluate_precisions; surface them so a 2-bit run's
                  # offline readout is not silently missing from the EVAL line.
                  "quant_bw": args.bit_width,
                  "quant_wer": (prec.get(f"bw{args.bit_width:g}") or prec.get("ternary") or {}).get("wer")}
            history.append(ev)
            print("EVAL " + json.dumps(ev), flush=True)
            set_precision(model, args.bit_width, alpha)  # restore training precision
        if args.save_dir and args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(Path(args.save_dir) / "last.pt", model, step + 1, args)
        # Step-numbered checkpoints run on their OWN cadence, deliberately not
        # nested inside `--save-every`: nesting them meant the two periods had to
        # coincide, so a run with --save-every 250 and --keep-step-checkpoints 400
        # only ever wrote at multiples of 2000 (2026-10-19: two 1.7B runs were
        # thought to lack the flag entirely; they had it, and the cadences simply
        # never met).
        step_path = step_checkpoint_path(args.save_dir, step + 1, args.keep_step_checkpoints)
        if step_path is not None and not step_path.exists():
            save_checkpoint(step_path, model, step + 1, args)
# Wrap up: persist the history, the timings, the final checkpoint, and run
# the end-of-run evaluation. The run's JSON is the artifact of record.
    results["history"] = history
    results["qat_seconds"] = time.perf_counter() - started
    if torch.cuda.is_available():
        results["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    if args.op_rollout or args.aligned_targets:
        results["on_policy_examples"] = len(op_examples)
        results["on_policy_utterances"] = len(op_utterances)
        results["mix_size"] = len(train_examples)
    if args.save_dir:
        save_checkpoint(Path(args.save_dir) / "last.pt", model, args.steps, args)
    if qec is not None:
        qec.close()  # eval is hook-free; remove the training-only observer

    print("=== ablations (offline WER) ===", flush=True)
    disable = getattr(model, "gradient_checkpointing_disable", None)
    if callable(disable):
        disable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    with torch.no_grad():
        set_precision(model, 1.0, 0.0)
        results["fp16"] = evaluate(wrapper, eval_utts, args.eval_n)
        set_precision(model, 1.0, 1.0)
        results["binary"] = evaluate(wrapper, eval_utts, args.eval_n)
        set_precision(model, 1.58, 1.0)
        results["ternary"] = evaluate(wrapper, eval_utts, args.eval_n)
        # The training width must be in the run record even when it is neither
        # binary nor ternary; otherwise a 4-bit run's own readout is missing
        # from its end-of-run JSON.
        if args.bit_width not in (1.0, 1.58):
            set_precision(model, args.bit_width, 1.0)
            results["quantized"] = evaluate(wrapper, eval_utts, args.eval_n)
            results["quantization_code_stats"] = int4_code_stats(model)
    print(
        json.dumps(
            {k: results[k] for k in ("pretrained", "fp16", "binary", "ternary", "quantized")
             if k in results},
            indent=2,
        ),
        flush=True,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{args.policy}_bw{args.bit_width}_g{group_size}_lr{args.lr}_"
        f"{args.optimizer}_{args.alpha_mode}_ls{args.learnable_scale}_n{args.train_n}"
    )
    if args.qec_weight > 0:
        # Never let a QEC arm overwrite the control's results JSON.
        tag += f"_qec{args.qec_weight:g}_s{args.qec_stride}"
    if args.cotrain_fp_every > 0:
        tag += f"_ct{args.cotrain_fp_every}"
    if fp16_layers:
        digest = hashlib.sha1("\n".join(sorted(fp16_layers)).encode()).hexdigest()[:8]
        tag += f"_mix{len(fp16_layers)}_{digest}"
    if args.run_tag:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
            raise ValueError("--run-tag may contain letters, digits, '_' and '-' only")
        tag += f"_{args.run_tag}"
    (out_dir / f"stage1_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out_dir / f"stage1_{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
