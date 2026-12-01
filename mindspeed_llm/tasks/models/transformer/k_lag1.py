"""Single previous-token residual on the projected pre-RoPE key of dense d2."""
import torch


def mix_key(key, weight, context=None, layer=None):
    """key is [sequence, batch, groups, channels], with independent batch rows."""
    if context is None:
        previous = torch.zeros_like(key[:1])
    else:
        if not context.is_static_batching():
            raise ValueError("K lag-1 requires a static inference cache")
        slot = ("raw_key_lag1", getattr(context, "decoder_loop_visit", layer))
        memory = context.key_value_memory_dict
        if slot not in memory:
            if context.sequence_len_offset:
                raise ValueError("Missing previous key at nonzero sequence offset")
            memory[slot] = (key.new_zeros((1, context.max_batch_size, *key.shape[2:])),
                            key.new_empty((0, context.max_batch_size)))
        start = context.batch_size_offset
        history = memory[slot][0][:, start:start + key.size(1)]
        previous = history.clone() if context.sequence_len_offset else torch.zeros_like(key[:1])
        history.copy_(key[-1:].detach())
    shifted = torch.cat((previous, key[:-1]), dim=0)
    return torch.addcmul(key, shifted, weight.reshape(1, 1, *key.shape[2:]))
