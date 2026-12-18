"""Opt-in fixed-step sr-49 LR only. Never change the running cosine queue."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import megatron.training
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

TRAIN_SHA = "24d9cdc4a00b1564f46b43ff1f7e6a5912682a2d2628bd9d3f2afd69afd9864e"


def next_lr(consumed_samples, batch, total_steps, peak):
    if batch <= 0 or total_steps <= 0 or consumed_samples < 0 or consumed_samples % batch:
        raise ValueError("The fixed-step schedule needs a complete optimizer batch")
    # Megatron initializes LR at step(0), then advances AFTER each update.
    k = consumed_samples // batch + 1
    fraction = (k - 0.5) / total_steps
    cooldown = min(1.0, max(0.0, (fraction - (1.0 - 0.78)) / 0.78))
    return peak * min(1.0, k / 30.0, max(0.015, 1.0 - 0.985 * cooldown))


class FixedStepWSD(OptimizerParamScheduler):
    """Only the fixed-batch LR curve. Do not change momentum or the objective."""

    def __init__(self, optimizer, *, batch, total_steps, peak, weight_decay):
        self.batch = batch
        self.horizon = total_steps
        super().__init__(
            optimizer=optimizer,
            init_lr=0.0,
            max_lr=peak,
            min_lr=peak * 0.015,
            lr_warmup_steps=30 * batch,
            lr_decay_steps=total_steps * batch,
            lr_decay_style="sr49_fixed",
            start_wd=weight_decay,
            end_wd=weight_decay,
            wd_incr_style="constant",
            wd_incr_steps=total_steps * batch,
            use_checkpoint_opt_param_scheduler=False,
            override_opt_param_scheduler=False,
        )

    def get_lr(self, param_group):
        return next_lr(self.num_steps, self.batch, self.horizon, param_group.get("max_lr", self.max_lr))

    def state_dict(self):
        return dict(super().state_dict(), sr49_batch=self.batch, sr49_horizon=self.horizon)

    def load_state_dict(self, state_dict):
        if (state_dict.get("sr49_batch"), state_dict.get("sr49_horizon")) != (self.batch, self.horizon):
            raise ValueError("Cannot change WSD horizon or batch on resume")
        if self.num_steps:
            raise ValueError("Restore only into a fresh scheduler")
        super().load_state_dict(state_dict)


def build_scheduler(optimizer, args):
    if (
        args.lr_decay_style != "WSD"
        or args.lr_wsd_decay_style != "linear"
        or args.lr_wsd_decay_iters != round(0.78 * args.train_iters)
        or args.lr_warmup_iters != 30
        or args.lr_warmup_fraction is not None
        or args.lr_decay_iters not in (None, args.train_iters)
        or abs(args.min_lr - 0.015 * args.lr) > 1e-12
        or args.global_batch_size != 8
        or args.rampup_batch_size is not None
        or args.weight_decay_incr_style != "constant"
    ):
        raise ValueError("Incompatible fixed-batch sr-49 recipe")
    args.lr_decay_iters = args.train_iters
    return FixedStepWSD(
        optimizer,
        batch=args.global_batch_size,
        total_steps=args.train_iters,
        peak=args.lr,
        weight_decay=args.weight_decay,
    )


def install():
    # Local to this opt-in process. MindSpeed calls Megatron's setup_model_and_optimizer
    # after parsing arguments. Install before that call so resume loads the right state.
    from megatron.training import training

    def make_scheduler(optimizer):
        return build_scheduler(optimizer, training.get_args())

    training.get_optimizer_param_scheduler = make_scheduler


def audit(src, output):
    # Extract only the reviewed arithmetic function from the exact archived commit.
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("Unexpected sr-49 snapshot")
    (fn,) = (
        item
        for item in ast.parse(raw).body
        if isinstance(item, ast.FunctionDef) and item.name == "clock_wsd_schedule"
    )
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    ref = ns[fn.name]
    report = {}
    for n in (1526, 1903, 7630, 9511):
        max_error = 0.0
        for peak in (0.0003, 0.0006, 0.0012):
            opt = SimpleNamespace(param_groups=[{}])

            def build():
                return build_scheduler(
                    opt,
                    SimpleNamespace(
                        lr=peak,
                        min_lr=peak * 0.015,
                        lr_decay_style="WSD",
                        lr_wsd_decay_style="linear",
                        lr_wsd_decay_iters=round(0.78 * n),
                        lr_warmup_iters=30,
                        lr_warmup_fraction=None,
                        lr_decay_iters=None,
                        train_iters=n,
                        global_batch_size=8,
                        rampup_batch_size=None,
                        weight_decay_incr_style="constant",
                        weight_decay=0.1,
                    ),
                )

            scheduler = build()
            for k in range(1, n + 1):
                if k in (121, n // 2):
                    snapshot = scheduler.state_dict()
                    scheduler = build()
                    scheduler.load_state_dict(snapshot)
                value = opt.param_groups[0]["lr"]
                goal = ref(k, (k - 0.5) / n, peak)[0]
                max_error = max(max_error, abs(value - goal))
                scheduler.step(8)
        if max_error > 1e-14:
            raise ValueError((n, max_error))
        report[n] = dict(values=n * 3, max_abs_error=max_error, resume_at=[120, n // 2 - 1])
    output.write_text(
        json.dumps(
            dict(
                verified=True,
                author_sha256=TRAIN_SHA,
                variable_batch=False,
                clock="fixed_steps",
                cases=report,
            ),
            indent=2,
        )
    )
    print("Verified LR values", sum(row["values"] for row in report.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    audit(a.source, a.out)
