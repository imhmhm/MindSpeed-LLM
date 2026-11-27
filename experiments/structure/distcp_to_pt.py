#!/usr/bin/env python
# Convert mcore distributed-checkpoint (torch_dist, the default since mcore 0.13) to the
# legacy `iter_XXXXXXX/mp_rank_XX/model_optim_rng.pt` layout expected by convert_ckpt_v2.py.
#
# Works for TP=1/PP=1 training runs (our s1 experiments: 4x910B pure DP), where mcore's
# dist-ckpt stores per-layer weights stacked on axis 0 under layer-less keys
# (e.g. `decoder.layers.self_attention.linear_qkv.weight` of shape (24, ...)). This script
# unstacks them into `decoder.layers.{i:02d}...` keys and merges `common.pt` (args) back in.
#
# Usage:
#   PYTHONPATH=$CODE_DIR python experiments/structure/distcp_to_pt.py \
#       --ckpt-dir <run>/ckpt [--iters 5000,20400] [--out <run>/ckpt_legacy]
import argparse
import os
import shutil
import sys

import torch

from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

IGNORE_PREFIXES = ('optimizer.', 'rng_state', 'rerun_state_machine')

# MindSpeed local impl fuses the pre-attn/pre-mlp RMSNorm weight into the following linear
# (`self_attention.linear_qkv.layer_norm_weight` / `mlp.linear_fc1.layer_norm_weight`); the
# converter's canonical mapping expects standalone module names. Rename on unstack.
FUSED_NORM_RENAMES = {
    'self_attention.linear_qkv.layer_norm_weight': 'input_layernorm.weight',
    'mlp.linear_fc1.layer_norm_weight': 'pre_mlp_layernorm.weight',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-dir', required=True, help='distcp ckpt root (contains iter_*/)')
    ap.add_argument('--iters', default=None, help='comma-separated iterations; default: all')
    ap.add_argument('--out', default=None, help='output root; default: <ckpt-dir>_legacy')
    args = ap.parse_args()

    out_root = args.out or os.path.splitext(args.ckpt_dir.rstrip('/'))[0] + '_legacy'
    iters = [int(x) for x in args.iters.split(',')] if args.iters else None

    iter_dirs = sorted(d for d in os.listdir(args.ckpt_dir) if d.startswith('iter_'))
    if iters is not None:
        iter_dirs = [d for d in iter_dirs if int(d.split('_')[-1]) in iters]
    assert iter_dirs, f'no iter_* dirs under {args.ckpt_dir}'

    for d in iter_dirs:
        src = os.path.join(args.ckpt_dir, d)
        common_pt = os.path.join(src, 'common.pt')
        assert os.path.isfile(common_pt), f'{common_pt} missing (not a torch_dist ckpt?)'
        common = torch.load(common_pt, map_location='cpu', weights_only=False)
        margs = common['args']
        num_layers = margs.num_layers

        flat_path = os.path.join(out_root, f'.flat_{d}.tmp')
        os.makedirs(out_root, exist_ok=True)
        dcp_to_torch_save(src, flat_path)
        flat = torch.load(flat_path, map_location='cpu', weights_only=False)

        model_sd, n_stacked = {}, 0
        for k, v in flat.items():
            if any(k.startswith(p) for p in IGNORE_PREFIXES) or '_extra_state' in k:
                continue
            if k.startswith('decoder.layers.'):
                assert isinstance(v, torch.Tensor) and v.shape[0] == num_layers, \
                    f'{k}: expected stacked tensor with axis0={num_layers}, got {tuple(v.shape)}'
                rest = FUSED_NORM_RENAMES.get(k[len('decoder.layers.'):], k[len('decoder.layers.'):])
                for i in range(num_layers):
                    # converter expects unpadded layer indices (decoder.layers.0.*)
                    model_sd[f'decoder.layers.{i}.{rest}'] = v[i].clone()
                n_stacked += 1
            else:
                model_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v

        rank_dir = os.path.join(out_root, d, 'mp_rank_00')
        os.makedirs(rank_dir, exist_ok=True)
        payload = {
            'iteration': common.get('iteration', int(d.split('_')[-1])),
            'args': margs,
            'checkpoint_version': common.get('checkpoint_version', 3.0),
            'model': model_sd,
            'optimizer_state_dict': None,
            'rng_state': None,
        }
        torch.save(payload, os.path.join(rank_dir, 'model_optim_rng.pt'))
        os.remove(flat_path)
        print(f'{d}: {len(model_sd)} weights ({n_stacked} stacked keys split over {num_layers} layers) '
              f'-> {rank_dir}/model_optim_rng.pt')

    with open(os.path.join(out_root, 'latest_checkpointed_iteration.txt'), 'w') as f:
        f.write(iter_dirs[-1].split('_')[-1])
    print('done ->', out_root)


if __name__ == '__main__':
    main()
