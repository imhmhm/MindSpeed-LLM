"""Incremental evaluation of a gated causal depthwise convolution in a repeated decoder."""
import torch


def cached_gated_conv(bcx, weight, context, layer_number=None):
    """Preserve the k-1 gated inputs of each logical visit in a static cache."""
    left = weight.size(-1) - 1
    b, c, x = bcx.chunk(3, dim=-1)
    bx = (b * x).transpose(0, 1)  # sequence, batch, channels
    slot = getattr(context, "decoder_loop_visit", layer_number)
    if slot is None:
        raise ValueError("A layer number or logical visit is required for the convolution cache")
    buffers = context.key_value_memory_dict
    if slot not in buffers:
        if context.sequence_len_offset:
            raise ValueError("Missing gated-convolution prefix for this logical visit")
        history = bx.new_zeros((left, context.max_batch_size, weight.size(0)))
        # Both buffers follow StaticInferenceContext's time-major batch-reorder API.
        buffers[slot] = (history, bx.new_empty((0, context.max_batch_size)))
    start = context.batch_size_offset
    history = buffers[slot][0][:, start:start + bx.size(1)]
    if context.sequence_len_offset == 0:
        history.zero_()
    inputs = torch.cat((history, bx), dim=0)
    y = torch.nn.functional.conv1d(inputs.permute(1, 2, 0), weight,
                                   groups=weight.size(0))
    if left:
        history.copy_(inputs[-left:].detach())
    return c * y.transpose(1, 2)
