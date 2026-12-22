# 22.8M SWE-PreTrain on Ascend 910B1

This experiment compares the published single-pass Inkling 2 Mini backbone with a d2 hybrid of similar non-embedding size. The original matrix crossed the two backbones with AILab digit/CJK and the author’s CopyTikTok. Its baseline models used untied input and output embeddings. Both arms train with native Megatron DP, AdamW, and the same role/copy, conjugate-CE and two tool-MTP losses. The 3/91 result in the blog uses the published 62.88B-token checkpoint and a separate execution harness.

## Full-data R3 jobs

Use `wisemlops/jobs/job_launcher_swe.sh` with `JOB_INDEX=1` for D2-CCFS-CFCSx2 (AdamW, IndexedDataset) or `JOB_INDEX=2` for D2-CSCFx3 (Muon + AdamW, IndexedDataset). Both share their vocabulary matrix and disable MTP. The cosine peaks are 0.0012 and 0.005 respectively. Job 2 has global attention in layers 4, 8 and 12 and a separate checkpoint directory. Its 0.005 peak applies to both the Muon projections and the AdamW groups, including the shared vocabulary. Both numbered jobs read the same indexed release directly from the warmup mount. See [the launch guide](FULL.md) for storage and resume settings.

## Local R3 queue

Run `python experiments/swe_pretrain/r3_matrix.py "$ROOT"` from the framework checkout to resume a stopped local queue. The scheduler reads `$ROOT/results/swe_pretrain/r3/active_scope.json` at startup. For a d2-only 2B pass after the full 0.4B matrix, the file contains `{"tier":"2b","active":["d2"],"paused":["inkling"]}`. Keep the original shortlist and checkpoint directories intact. The filtered queue reuses completed scores, writes `analysis_2b_d2.json`, then schedules one fixed-step AILab WSD comparison and stops. The two-backbone schedule remains available when no scope file exists.

The optional `python experiments/swe_pretrain/r3_lr_extension.py "$ROOT"` previews the extra AILab 0.4B trials. Use `--prioritize` once while a D2 2B job is active to prepare the independent `r3/lr_extension` queue. The serial D2 scheduler reads the request on its next startup or verified handoff, completes the active job and its evaluation, runs the extra trials and resumes its original shortlist. Keep only one scheduler running. Each new layout must pass CPU/NPU parity, then each trial must pass its 120-step checkpoint check. Evaluate on the AILab training template.

The [LFM3-1.7B-Base layer list](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/config.json) is CCF + (CSCF)×5 + C. D2-CSCFx3 repeats the interior cycle. D2-LFM3-12 keeps the ends with two interior cycles and changes the convolution count. Compare D2-CFCSx3 at fixed counts to isolate the position of global attention.

## Current 21-source release

Use the [full-data MTP job and local reproduction instructions](FULL.md) for the December 17 experiment. It uses the updated AILab digit/CJK tokenizer and tool template and an original-format CopyTikTok control. AgenticBPB always uses the training renderer. AILab evaluates local tool messages, while CopyTikTok and the published weights use the upstream text. Both cover the same 495 sessions and 6,968,299 argument bytes. Historical cross-template scores are excluded from all selections. The older general80 experiment below remains reproducible as an independent baseline.

The paired Megatron IndexedDataset reader is available via `SWE_DATA_FORMAT=indexed`. It shares one sample plan across the text and category fields. See [conversion, checks and launch instructions](FULL.md).

## Pinned upstream inputs

Use the public SWE-PreTrain checkout at `3790e6bfa46cdea50c70f108475eb73aea0c4e49` as `SWE_UPSTREAM`. The original evaluation anchor uses `wchai/swe-pretrain-swarm-recipe-22.8m-hf` at `fc5cc9d2ca577bb17c87298ad06bf1402f66cfe9`. The training loss follows the role/copy branch in the [author's recipe](https://github.com/wenhaochai/swe-pretrain-swarm/blob/939f4f433dc4afeb2f856befb0a0896b2762078a/sr-49/data-native-heavy-15m/recipe/train.py). The architecture and data licenses are provided with the original checkouts.

## Historical general80 runs (v1)

Build the AILab release with `build_tokenizer.py STUDY DEST` using the audited tokenizer research directory beside the original HF model. The HF folder includes `tokenizer.model`, its template, generation stop IDs, and `tool_protocol.py` for SDK argument normalization and parsing a generated turn. Model weights are saved by each training job. A raw document uses BOS/EOS from IDs 1/2. An HF chat prompt inserts exactly one BOS. Strict HF decoding uses `skip_special_tokens=False` to preserve protocol tokens. Use `tool_protocol.normalize(messages)` for string-encoded SDK arguments and `tool_protocol.declarations(tools)` to normalize tool schemas.

## Preparing data

Use the pinned upstream `data/build_extra.py` for the official decontamination and `data/build_mix.py` for the full manifest. `mix_sample.py SPEC FLASH EXTRA WORK` selects complete sessions by a stable hash of the ID, validates per-source session/byte counts, and interleaves sessions by an independent portion of the same hash. `data.py SOURCE.jsonl.gz HF_FOLDER OUTPUT --workers 16` builds uint16 target IDs, nine category labels, document offsets and a hash receipt. Use one immutable stream for both arms. Parsing a previously rendered session must reconstruct the original rendering exactly. Source tool declarations already embedded in the system message are parsed before applying the AILab template. The Flash source's extra schema metadata was absent from the author's transcript.

A previously rendered, ID-less archive may omit the result of a call. Its offline conversion keeps the observed messages in their original order and lists each such session in `unpaired_archive.jsonl`. The normal serving template continues to validate complete parallel tool batches. `prefix_receipt.py PACKED OUT --source-order SOURCE_ORDER --steps 1526` reports positions by source, effective target counts and hashes of the exact contiguous prefix consumed by the single-pass Megatron sampler. `mix_budget.py SAMPLE PACKED OUT` estimates a native-token full pass with a separate token-to-byte ratio for each of the 21 sources and a stratified bootstrap.

Use `verify_stream.py HF_FOLDER DEV_DATA DEV_TRACES RESULT.json` to compare the native stream, HF generation interface, decoded text and repository-held-out argument bytes. `verify_objective.py` checks both sides of document/row boundaries, fractional weights, the conjugate CE backward pass, and detached horizon targets. `parity.py`, `verify_band.py` and `verify_published.py` exercise end-to-end, relative window and original checkpoint parity. Both benchmark and quality jobs check gradient flow in the real MindSpeed worker on every rank.

## WISEMLOps job

From the MindSpeed-LLM root, set the absolute paths below to the prepared mounts. On the evaluation machine `SWE_ASSETS/hf_model/ailab_swe_v1` points to the tokenizer release, and `SWE_DATA/ml_data__ailab_swe_v1/<dataset>` points to a directory prepared by `data.py`.

```bash
export SWE_ASSETS=/absolute/path/to/assets
export SWE_DATA=/cache/swe22
export SWE_DEV=/cache/swe22/dev
export SWE_UPSTREAM=/absolute/path/to/swe-pretrain
export SWE_SAVE=/absolute/checkpoint/path/inkling_run
export SWE_ATTENTION=split SWE_LOSS=swarm MA_NUM_GPUS=8
bash wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh inkling \
    seq-length=32768 train-iters=120 dataset_name=bench
```

Use `d2` for the second arm with a separate save directory. The single-node job supports TP=PP=CP=1, MBS=1 and one microbatch per DP rank. Interrupted jobs reload the model, optimizer, scheduler and RNG from the same checkpoint path. The stored recipe identifies the stream, training schedule and architecture. `SWE_ATTENTION=tiled` selects the unfused relative-bias reference. `SWE_LOSS=role` selects the role-weighted diagnostic. `split` retains the sink and query-specific relative bias and sends far causal GQA through CANN. Both implementations bypass the public inference-only Triton functions.

The 22.8M figure counts non-embedding parameters. The historical 0.28B and mainline 0.56B sizes also count model parameters. The standard training budgets are 0.4B, 2B, 20B and 100B tokens. The SWE corpus has a separate single-pass budget for each tokenizer.

For the local AILab pair, source the Ascend environment and validate the data, mask, 21-source timing receipts and projected hours before launching.

```bash
python experiments/swe_pretrain/local_wave.py EXPERIMENT_ROOT --tier 400m --seed 3668 \
    --source-order /cache/swe22_mix/sample/source_order.jsonl --plan-only
```

Remove `--plan-only` to launch the two WiseMLOps jobs and independent Dev scoring. Each arm starts a 1,526-step cosine schedule from scratch or resumes its own matching checkpoint. Outputs live under `results/swe_pretrain/ailab_400m_s3668` and `checkpoints/swe22/ailab_400m_s3668`. The 2B tier needs a larger verified stream and its own source order. Specify `--tier 2b --dataset NAME` and the paired seed. The runner refuses short streams. The preflight forecast uses all reported steps from prior 21-source training. The 20 + 100 steady-state window remains available separately.

 To score a saved checkpoint independently, launch `score_dev.py` with torchrun on eight ranks, positional arguments `ARM CHECKPOINT DEV_DATA OUTPUT`. For the published checkpoint use arm `published` and prepare its unchanged CopyTikTok Dev input via `prepare_anchor.py`. `compare_scores.py` compares two finished Dev runs, weighting by argument bytes and resampling the same 66 repositories in pairs.

For the AILab tool-boundary audit, run `verify_closing.py HF_FOLDER DEV_DATA DEV_TRACES RESULT.json` and then `score_dev.py ... --closing` in a separate output directory. This reports the binary log-odds of the native JSON closing piece on all observed calls. `verify_causality.py ARM CHECKPOINT DEV_DATA RESULT.json --device npu:0` perturbs a future suffix and an earlier packed document and repeats the original forward pass on trained weights.

For an exact native corpus count, `count_corpus.py EXTRA_DIR MIX_MANIFEST FLASH_PACK_RECEIPT HF_FOLDER SCRATCH RESULT --workers N` reads the upstream gzip members, checks every source's original byte and session totals, and caches verified batches without saving a second full token stream. Previously rendered records can carry typed JSON arguments such as null. The offline renderer preserves the serialized value, while the public tool interface requires a JSON object. A rejected source row remains in the ledger; an acceptance-only parser extension can replay the rejected IDs using `--recover-from INITIAL_RESULT`.

## Local 8-card results

The published checkpoint scored 0.131598 AgenticBPB on all 495 Flash Dev sessions. The historical pilots trained from scratch on 280,231,936 native tokens per arm. They completed their own annealing schedules and are excluded from the 0.4B tier. The endpoints scored 1.316720 for d2 and 1.483934 for Inkling. A complete pass under the AILab tokenizer contains 78,032,506,776 tokens. See the [tokenizer, throughput, architecture and quality receipts](local_910b1.json). The separate subset91 rollout requires an isolated grading host.
