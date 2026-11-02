#!/usr/bin/env python
# Long-sequence throughput benchmark for the s1 structure experiments.
#
# Measures, per HF-converted checkpoint (see eval_lmeval.sh for conversion):
#   - prefill: pure-forward throughput at seq in {4k,8k,16k,32k,64k} (+ peak NPU memory)
#   - decode:  step decode throughput after a short prompt (use_cache=True), batch 1
#
# All throughput numbers are per a single NPU (one model instance per device),
# i.e. the reported tok/s IS tok/s/NPU.
#
# This is an inference-state structural-speed comparison (attn vs SWA vs GDN-recurrent),
# not a quality eval; contexts beyond the 4k training length measure speed only.
#
# Usage:
#   python bench_longseq.py --hf-dir <dir> --mode b1_gdn2to1 [--device npu:0] \
#       [--seqs 4096,8192,16384,32768,65536] [--out bench_results/<mode>.json]
import argparse
import json
import os
import time

import torch


def time_fn(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize() if torch.npu.is_available() else torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize() if torch.npu.is_available() else torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf-dir', required=True)
    ap.add_argument('--mode', required=True, help='experiment mode name, e.g. b1_gdn2to1')
    ap.add_argument('--device', default='npu:0')
    ap.add_argument('--dtype', default='bfloat16')
    ap.add_argument('--seqs', default='4096,8192,16384,32768,65536')
    ap.add_argument('--decode-prompt', type=int, default=512)
    ap.add_argument('--decode-steps', type=int, default=64)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.hf_dir, dtype=dtype, trust_remote_code=True)
    model.to(device).eval()
    vocab = model.config.vocab_size
    n_params = sum(p.numel() for p in model.parameters())

    results = {'mode': args.mode, 'hf_dir': args.hf_dir, 'device': str(device),
               'dtype': args.dtype, 'params_B': round(n_params / 1e9, 4), 'prefill': {}, 'decode': {}}

    # ---- prefill (pure forward, no cache) ----
    for seq in [int(x) for x in args.seqs.split(',')]:
        ids = torch.randint(0, vocab, (1, seq), device=device)
        try:
            t = time_fn(lambda: model(ids, use_cache=False))
            tok_s = seq / t
            mem = torch.npu.max_memory_allocated() / 2**30 if torch.npu.is_available() else torch.cuda.max_memory_allocated() / 2**30
            results['prefill'][seq] = {'sec': round(t, 4), 'tok_s_per_npu': round(tok_s, 1), 'peak_gib': round(mem, 2)}
            print(f'prefill seq={seq:6d}: {t*1e3:8.1f} ms  {tok_s:10.1f} tok/s/NPU  peak {mem:.2f} GiB', flush=True)
            del ids
        except RuntimeError as e:
            results['prefill'][seq] = {'error': str(e)[:200]}
            print(f'prefill seq={seq}: FAILED {str(e)[:120]}', flush=True)
            break

    # ---- decode (autoregressive steps with cache) ----
    torch.npu.reset_peak_memory_stats() if torch.npu.is_available() else torch.cuda.reset_peak_memory_stats()
    prompt = torch.randint(0, vocab, (1, args.decode_prompt), device=device)
    try:
        with torch.no_grad():
            out = model(prompt, use_cache=True)
            past = out.past_key_values
            # explicit step loop for accurate timing
            tok = out.logits[:, -1:].argmax(dim=-1)
            t0 = time.perf_counter()
            for _ in range(args.decode_steps):
                o = model(tok, past_key_values=past, use_cache=True)
                past = o.past_key_values
                tok = o.logits[:, -1:].argmax(dim=-1)
            torch.npu.synchronize() if torch.npu.is_available() else torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            mem = torch.npu.max_memory_allocated() / 2**30 if torch.npu.is_available() else torch.cuda.max_memory_allocated() / 2**30
            results['decode'] = {'prompt': args.decode_prompt, 'steps': args.decode_steps,
                                 'sec': round(dt, 4), 'tok_s_per_npu': round(args.decode_steps / dt, 1),
                                 'peak_gib': round(mem, 2)}
            print(f'decode: {args.decode_steps} steps in {dt:.3f}s -> {args.decode_steps/dt:.1f} tok/s/NPU, peak {mem:.2f} GiB', flush=True)
    except RuntimeError as e:
        results['decode'] = {'error': str(e)[:200]}
        print(f'decode: FAILED {str(e)[:150]}', flush=True)

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        'bench_results', f"{args.mode}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print('saved ->', out_path)


if __name__ == '__main__':
    main()
