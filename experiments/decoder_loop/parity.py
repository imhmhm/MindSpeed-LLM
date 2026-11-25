"""Compare shared native MoE visits to an explicitly untied graph at identical weights."""
import json
import os
from pathlib import Path

import torch
from pretrain_gpt import model_provider
from megatron.training import get_args
from megatron.training.initialize import initialize_megatron


def main(check_tied=None, configure_reference=None):
    initialize_megatron()
    args = get_args()
    tied = model_provider().bfloat16().npu()
    diagnostics = check_tied(tied) if check_tied else {}
    reference = model_provider().bfloat16().npu()
    extra = model_provider().bfloat16().npu()
    for replica in (reference, extra):
        replica.load_state_dict(tied.state_dict())
        if configure_reference:
            configure_reference(replica)
    if args.num_layers != 4 or args.decoder_loop not in ("layer", "middle"):
        raise ValueError("Parity probe expects four physical layers and a loop")
    order = [0,0,1,1,2,2,3,3] if args.decoder_loop == "layer" else [0,1,2,1,2,3]
    visited = set()
    copies = []
    for i in order:
        source = extra if i in visited else reference
        copies.append(source.decoder.layers[i])
        visited.add(i)
    reference.decoder.layers = torch.nn.ModuleList(copies)
    tokens = torch.randint(0, args.padded_vocab_size, (1, args.seq_length+1), device="npu")
    pos = torch.arange(args.seq_length, device="npu")[None]
    def backward(model):
        out = model(tokens[:, :-1].contiguous(), pos, None)
        loss = torch.nn.functional.cross_entropy(out.flatten(0, 1).float(), tokens[:, 1:].flatten())
        loss.backward()
        return out.detach()
    a = backward(tied)
    mode = args.decoder_loop
    args.decoder_loop = None
    b = backward(reference)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    named = dict(reference.named_parameters())
    errors = {}
    for name, p in tied.named_parameters():
        if name.startswith("decoder.layers."):
            _, _, idx, suffix = name.split(".", 3)
            grads = [named[f"decoder.layers.{j}.{suffix}"].grad.float()
                     for j, i in enumerate(order) if i == int(idx)]
            expected = sum(grads)
        else:
            expected = named[name].grad.float()
        actual = p.grad.float()
        error = (actual-expected).norm()/expected.norm().clamp_min(1e-20)
        errors[name] = float(error)
        if not torch.isfinite(error) or error > 0.01:
            raise ValueError(f"{name}: relative L2 {error.item()}")
    Path(os.environ["PARITY_RESULT"]).write_text(json.dumps(dict(
        loop=mode, visits=order, logits_max_abs=float((a-b).abs().max()), gradient_relative_l2=errors,
        **diagnostics), indent=2)+"\n")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
