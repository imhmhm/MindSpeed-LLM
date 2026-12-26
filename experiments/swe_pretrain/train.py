"""Native MindSpeed/Megatron DP pretraining on the packed SWE token/category stream."""

from functools import partial
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from mindspeed_llm import megatron_adaptor
from megatron.training import get_args, get_tokenizer
from megatron.core import parallel_state as ps
from megatron.core.enums import ModelType
from megatron.core.transformer.module import MegatronModule
from megatron.training.arguments import core_transformer_config_from_args
from mindspeed_llm.training.training import pretrain
from models import backbone, initialize, weighted_ce, BOS, EOS, VOCAB
from packed import Packed
from swe_batch import UpdateRows, accumulation_steps, micro_loss
from objective import role_weights, auxiliary_scale, conjugate_map, valid_categories
from auxiliary import Horizon
from swe_arch import checked_width, recipe_width, reject_rotary_override, validate_architecture
from d2_layout import DEFAULT, model_code
from r3_recipe import ablation, matrix_names, muon_route, skip_decay_with_input_embedding, share


def datasets(counts):
    args = get_args()
    tokenizer = Path(args.tokenizer_name_or_path)
    data_format = os.environ.get("SWE_DATA_FORMAT", "packed")
    data_path = Path(args.data_path[0])
    marker = os.environ.get("SWE_MANIFEST", "ready.json")
    if data_format == "indexed":
        from indexed_swe import make_datasets

        if len(args.data_path) != 1 or data_path.name != "part-000_text_document":
            raise ValueError("Expected exactly one R2 IndexedDataset prefix")
        train, valid = make_datasets(
            data_path.parent, tokenizer, args.seq_length, args.global_batch_size, marker,
            data_cache_path=getattr(args, "data_cache_path", None),
        )
    elif data_format == "packed":
        train = Packed(data_path.parent, args.seq_length, tokenizer, marker, args.global_batch_size)
        valid = Packed(Path(os.environ["SWE_DEV"]), args.seq_length, tokenizer)
    else:
        raise ValueError(f"Unknown SWE_DATA_FORMAT {data_format}")
    if os.environ.get("SWE_PAIRED_PREFIX"):
        from paired_budget import PairedPrefix

        limit = json.loads(os.environ["SWE_PAIRED_PREFIX"])
        train = PairedPrefix(train, limit, args.seq_length, args.global_batch_size, args.train_iters)
    if len(train) < counts[0]:
        raise ValueError(f"Short training stream: {len(train)} < {counts[0]}")
    if torch.distributed.get_rank() == 0:
        signature = dict(
            arm=os.environ["SWE_ARM"],
            attention=os.environ.get("SWE_ATTENTION", "tiled"),
            objective=os.environ.get("SWE_LOSS", "role"),
            seed=args.seed,
            seq_length=args.seq_length,
            ffn_hidden_size=checked_width(args.ffn_hidden_size),
            global_batch=args.global_batch_size,
            steps=args.train_iters,
            optimization="adamw_cosine",
            lr=args.lr,
            min_lr=args.min_lr,
            train=train.meta,
            validation=valid.meta,
        )
        if settings := ablation(args):
            signature["ablation"] = settings
            if settings["optimizer"] == "muon-legacy":
                signature["optimization"] = "muon_legacy_adamw_cosine"
            if settings["scheduler"] == "sr49_fixed":
                signature["optimization"] = signature["optimization"].removesuffix("cosine") + "sr49_fixed"
        code = model_code(signature["arm"], os.environ.get("SWE_D2_PATTERN", DEFAULT))
        signature["model_code"] = code
        print(f"SWE model_code={code} ffn_hidden_size={args.ffn_hidden_size} optimizer={args.optimizer} peak={args.lr}", flush=True)
        if settings and "rope_bases" in settings:
            print(f"SWE D2 full-head RoPE bases={settings['rope_bases']}", flush=True)
        manifest = Path(os.environ["SWE_SAVE"]) / "recipe.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            # Existing R2/R3 checkpoints predate display codes. Derive them without rewriting.
            old["ffn_hidden_size"] = recipe_width(old)
            if old["ffn_hidden_size"] != signature["ffn_hidden_size"]:
                raise ValueError("SWE_SAVE contains a different FFN width. Choose a new run directory.")
            old.setdefault("model_code", model_code(old["arm"], old.get("ablation", {}).get("pattern", DEFAULT)))
            if old != signature:
                raise ValueError("Checkpoint directory belongs to a different SWE recipe or training stream")
        else:
            manifest.write_text(json.dumps(signature, indent=2))
    return train, valid, None


class SWEModel(MegatronModule):
    def __init__(self, config):
        super().__init__(config)
        args = get_args()
        self.backbone = backbone(os.environ["SWE_ARM"], ffn_hidden_size=args.ffn_hidden_size)
        initialize(self.backbone, args.seed)
        settings = ablation(args) or {}
        self.share_embeddings_and_output_weights = settings.get("tied", False)
        self.input_scale = settings.get("input_scale", 1.0)
        if self.share_embeddings_and_output_weights:
            share(self.backbone, self.input_scale)
        self.muon_names = matrix_names(self.backbone)
        self.probe_names = (
            ("embed.weight", "layers.0.ff.weight", "layers.11.down.weight", "lm_head.weight")
            if os.environ["SWE_ARM"] == "d2"
            else (
                "embed.weight",
                "layers.0.q_proj.weight",
                "layers.11.down_proj.weight",
                "lm_head.weight",
            )
        )
        if self.share_embeddings_and_output_weights:
            self.probe_names = self.probe_names[1:]
        self.probe_grads = {}
        params = dict(self.backbone.named_parameters())

        def capture(name):
            def hook(grad):
                self.probe_grads[name] = grad.detach().float().norm()

            return hook

        self.probe_handles = [params[n].register_hook(capture(n)) for n in self.probe_names]
        self.probe_started = False
        self.auxiliary = os.environ.get("SWE_LOSS", "role") == "swarm"
        self.horizons = torch.nn.ModuleList()
        if self.auxiliary and settings.get("mtp", True):
            generator = torch.Generator().manual_seed(args.seed + 3030)
            self.horizons = torch.nn.ModuleList(Horizon(512, k, generator) for k in (2, 3))
        if self.auxiliary:
            tok = Path(args.tokenizer_name_or_path)
            if os.environ.get("SWE_REV") == "r2":
                pairs = np.load(tok / "conjugates.npy",allow_pickle=False)
                assert pairs.shape == (VOCAB,) and pairs.min() >= -1 and pairs.max() < VOCAB
            else:
                pairs = conjugate_map(tok / "tokenizer.model")
            self.register_buffer("conjugates", torch.tensor(pairs), persistent=False)

    def use_muon_for_parameter(self, name, param):
        return muon_route(self.muon_names, name, param)

    def shared_embedding_or_output_weight(self):
        return self.backbone.lm_head.weight

    def set_input_tensor(self, tensor):
        assert tensor is None or (isinstance(tensor, list) and tensor == [None])

    def forward(self, ids, targets, cats, progress, weights=None):
        if self.training and torch.is_grad_enabled() and self.probe_handles:
            if self.probe_started:
                assert set(self.probe_grads) == set(
                    self.probe_names
                ), f"Missing trunk gradients {self.probe_grads.keys()}"
                norms = {k: float(v) for k, v in self.probe_grads.items()}
                assert all(0 < n < float("inf") for n in norms.values()), norms
                print(f"SWE gradient probe rank {torch.distributed.get_rank()}: {norms}", flush=True)
                for handle in self.probe_handles:
                    handle.remove()
                self.probe_handles.clear()
                self.probe_grads.clear()
            self.probe_started = True
        assert ids.shape[0] == 1
        ids = ids[0]
        targets = targets[0]
        cats = cats[0].long()
        # Reset at BOS markers written by the packer, even for fragments beginning midway through a session.
        start = (ids[1:] == BOS).nonzero().flatten() + 1
        cu = torch.cat((ids.new_zeros(1), start, ids.new_tensor([len(ids)]))).int()
        h = self.backbone.hidden(ids, cu)
        if self.training and torch.is_grad_enabled():
            assert h.requires_grad, "Hidden states detached inside the published inference code"
        head = self.backbone.lm_head.weight
        cats = valid_categories(ids, targets, cats, BOS, EOS)
        if weights is None:
            table = torch.tensor(role_weights(progress), device=ids.device, dtype=torch.float32)
            w = table[cats]
        else:
            if self.horizons or weights.dtype != torch.float32:
                raise ValueError("Accumulation needs FP32 weights and no MTP")
            w = weights
        h = h.to(head.dtype)
        if not self.auxiliary:
            return torch.stack((weighted_ce(h, head, targets, w), w.sum()))
        scale = auxiliary_scale(progress)
        drop = 0.03 * min(1.0, max(0.0, (1.0 - progress) / 0.18))
        h = torch.nn.functional.dropout(h, drop, training=self.training)
        eligible = (cats == 0) | (cats == 2) | (cats == 3) | (cats == 8)
        other = self.conjugates[targets].masked_fill(~eligible, -1) if scale else None
        values = [weighted_ce(h, head, targets, w, conjugates=other, beta=0.10 * scale), w.sum()]
        for horizon, multiplier in zip(self.horizons, (0.12, 0.06)):
            if scale and self.training:
                num, den = horizon(h, targets, cats, self.backbone.embed.weight, head, self.input_scale)
                values.extend((scale * multiplier * num, den))
            else:
                # Mark the inactive heads for Megatron's per-parameter ready hooks.
                zero = sum(p.view(-1)[0].float() * 0.0 for p in horizon.parameters())
                values.extend((zero, zero.detach()))
        return torch.stack(values)


def provider(pre_process=True, post_process=True, **kwargs):
    args = get_args()
    assert (
        pre_process
        and post_process
        and args.tensor_model_parallel_size
        == args.pipeline_model_parallel_size
        == args.context_parallel_size
        == 1
    )
    dp = ps.get_data_parallel_world_size()
    count = accumulation_steps(
        args.global_batch_size, dp, args.micro_batch_size,
        mtp=os.environ.get("SWE_LOSS") == "swarm" and os.environ.get("SWE_MTP") != "0",
        rampup=getattr(args, "rampup_batch_size", None),
    )
    print(f"SWE DP={dp} micro=1 accumulation={count} global_batch={args.global_batch_size}", flush=True)
    assert not args.calculate_per_token_loss and get_tokenizer().vocab_size in (VOCAB, (VOCAB+127)//128*128)
    validate_architecture(args)
    if os.environ.get("SWE_R3") != "1" and not args.untie_embeddings_and_output_weights:
        raise ValueError("SWE R2 requires untie-embeddings-and-output-weights=true")
    return SWEModel(core_transformer_config_from_args(args))


def loss_func(pair):
    all_pairs = pair.detach().clone()
    group = ps.get_data_parallel_group()
    torch.distributed.all_reduce(all_pairs, group=group)
    denominator = all_pairs[1].clamp_min(float(ps.get_data_parallel_world_size()))
    # Megatron averages DP gradients. The two-return schedule does not integerize soft weights.
    world = ps.get_data_parallel_world_size()
    loss = pair[0] * world / denominator
    metrics = {"lm loss": (all_pairs[0], denominator)}
    for i in range(2, len(pair), 2):
        denom = all_pairs[i + 1].clamp_min(8.0 * world)
        loss = loss + pair[i] * world / denom
        metrics[f"mtp{1+i//2} loss"] = (all_pairs[i], denom)
    return loss, metrics


def accumulated_loss(pair, *, global_weight, batch, count):
    if pair.numel() != 2:
        raise ValueError("SWE accumulation expects a single objective")
    numerator = pair[:1].detach().clone()
    torch.distributed.all_reduce(numerator, group=ps.get_data_parallel_group())
    # Megatron sums numerator and denominator separately for the logged step loss.
    metric_weight = global_weight.clamp_min(float(batch)) / count
    return micro_loss(pair[0], global_weight, batch), {"lm loss": (numerator[0], metric_weight)}


def load_row(batch):
    return tuple(batch[k].npu(non_blocking=True) for k in ("ids", "targets", "cats"))


def step(iterator, model, *, window=None):
    args = get_args()
    fraction = min(1.0, getattr(args, "curr_iteration", 0) / max(1, args.train_iters - 1))
    if torch.is_grad_enabled() and getattr(args, "curr_iteration", -1) == args.train_iters - 1:
        rank = torch.distributed.get_rank()
        print(
            f"SWE training peak rank {rank} allocated {torch.npu.max_memory_allocated()} "
            f"reserved {torch.npu.max_memory_reserved()} bytes",
            flush=True,
        )
    count = args.global_batch_size // ps.get_data_parallel_world_size()
    if count == 1:
        return model(*load_row(next(iterator)), fraction), loss_func
    from megatron.core.num_microbatches_calculator import get_num_microbatches

    if count != get_num_microbatches():
        raise ValueError("Unexpected SWE gradient accumulation count")
    row, weights, total = window.take(
        iterator, load_row, count, fraction, BOS, EOS, ps.get_data_parallel_group()
    )
    return model(*row, fraction, weights=weights), partial(
        accumulated_loss, global_weight=total, batch=args.global_batch_size, count=count
    )


if __name__ == "__main__":
    reject_rotary_override(sys.argv[1:])
    save = Path(os.environ["SWE_SAVE"])
    save.mkdir(parents=True, exist_ok=True)
    sys.argv[sys.argv.index("--save") + 1] = str(save)
    if (save / "latest_checkpointed_iteration.txt").is_file():
        sys.argv.extend(["--load", str(save), "--exit-on-missing-checkpoint"])
    datasets.is_distributed = True
    if os.environ.get("SWE_SR49_FIXED") == "1":
        from sr49_schedule import install
        if os.environ.get("SWE_R3") != "1":
            raise ValueError("The sr-49 scheduler is restricted to the R3 follow-up")
        install()
    skip_decay = skip_decay_with_input_embedding if os.environ.get("SWE_EMBED_NO_WD") == "1" else None
    if skip_decay and os.environ.get("SWE_R3") != "1":
        raise ValueError("Input embedding decay override requires an R3 recipe")
    pretrain(datasets, provider, ModelType.encoder_or_decoder, partial(step, window=UpdateRows()),
             no_wd_decay_cond=skip_decay)
