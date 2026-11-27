"""CPU reference for per-visit static convolution across chunk boundaries and batch reordering."""
import json
import torch

from megatron.core.inference.contexts.static_context import StaticInferenceContext
from mindspeed_llm.tasks.models.transformer.loop_conv_cache import cached_gated_conv


def check():
    torch.manual_seed(3668)
    torch.set_num_threads(1)
    hidden = 32
    kernel = torch.nn.Conv1d(hidden, hidden, 7, groups=hidden, bias=False)
    errors = {}
    with torch.no_grad():
        for dtype in (torch.float32, torch.bfloat16):
            kernel.to(dtype)
            inputs = {slot: torch.randn(2, 64, 3*hidden).to(dtype) for slot in (2, 4)}
            expected = {}
            for slot, activations in inputs.items():
                b, c, x = activations.chunk(3, dim=-1)
                bx = torch.nn.functional.pad((b*x).transpose(1, 2), (6, 0))
                expected[slot] = c * kernel(bx).transpose(1, 2)
            ctx = StaticInferenceContext(2, 64)
            outputs = {2: [], 4: []}
            start = 0
            for end in (2, 3, 11, 39, 40, 64):
                ctx.sequence_len_offset = start
                for slot, x in inputs.items():
                    ctx.decoder_loop_visit = slot
                    outputs[slot].append(cached_gated_conv(x[:, start:end], kernel.weight, ctx))
                start = end
            for slot in (2, 4):
                full = torch.cat(outputs[slot], dim=1)
                torch.testing.assert_close(full, expected[slot], atol=1e-5, rtol=1e-5)
            # Reset with just one live batch row, then reorder rows before continuing.
            ctx.reset()
            ctx.batch_size_offset = 1
            ctx.decoder_loop_visit = 2
            cached_gated_conv(inputs[2][1:, :5], kernel.weight, ctx)
            ctx.swap_key_value_dict([1, 0])
            ctx.batch_size_offset = 0
            ctx.sequence_len_offset = 5
            swapped = cached_gated_conv(inputs[2][1:, 5:10], kernel.weight, ctx)
            torch.testing.assert_close(swapped, expected[2][1:, 5:10], atol=1e-5, rtol=1e-5)
            errors[str(dtype)] = dict(max_abs=float(max((torch.cat(outputs[s], dim=1)-expected[s]).abs().max() for s in outputs)),
                                      batch_reorder_max_abs=float((swapped-expected[2][1:, 5:10]).abs().max()))
    return errors


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
