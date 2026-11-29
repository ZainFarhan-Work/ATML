# ATML PA4 — efficiency of LLMs (compression, attention/KV memory, speculative decoding)

Seed 6304. Run everything from this directory. Every reported number must trace to a file in `results/`.
Environment: the course venv (`transformers==4.57.1`, `huggingface_hub==0.36.2`). `PA4_DATA_DIR` / `PA4_WORK_DIR` override the data and
output locations (used on Kaggle). The staff data repo lives in `atml-pa4-datasets/` (git-ignored); `python scripts/setup_data.py --public`
inside it produced `data/public_locked/` and `data/local_source_revisions.json` (keep + report the latter).

## Task 1 — pruning & quantization (Qwen2.5-1.5B base, FP16, 6 GB GPU friendly)
```
python -m unittest tests.test_task1 -v                      # CPU unit tests (packing bytes, masks, exact budgets, AWQ fold equivalence)
python -m task1_compression.run --stage all                  # resumable; skips finished conditions (results/task1/conditions/<name>/)
python -m task1_compression.run --stage baseline calibrate p1 p2 nm24 sens_prune p3 q1 q2 sens_quant q3   # same, explicit
python -m task1_compression.analyze                          # tables, paired bootstrap CIs, figures, qualitative cases
```
Smoke test of the whole pipeline on tiny subsets: `PA4_WORK_DIR=$PWD/.smoke python -m task1_compression.run --smoke --stage all`.

Design (all fixed in `configs/task1.yaml` before any test result was seen)
* Eligible = q/k/v/o/gate/up/down of the 28 blocks (196 matrices); embeddings (tied with lm_head, counted once), norms, biases untouched.
* P1/P2: per-output-row unstructured pruning, k = round(s·d_in) per row; Wanda score uses ‖X_j‖₂ over the 128×512 calibration tokens taken from the
  *dense* model (no sequential re-calibration). Score distributions/outlier stats: `results/task1/score_stats.json`.
* P3: unit = one projection. Sensitivity candidates {isolated-removal ΔNLL probe, OWL outlier ratio, calibration layer-output error};
  rule s_u = clip(c − α·(log d_u − weighted mean), 0.10, 0.85), c by bisection, integer repairs ⇒ total zeroed eligible weights **exactly** equals P2's.
  (measure, α) chosen on the 32-sequence C4 *development* manifest only (`results/task1/selection/`, all candidates kept, α=0 = uniform allowed).
* Quantizer (shared by Q1/Q2/Q3): groups of 128 input columns, asymmetric, FP16 scale + uint8 zero-point per group, round-half-even, rows byte-aligned.
  Real bit-packing is implemented and unit-tested to equal the byte formula. Execution uses dequantised FP16 weights (no low-bit kernels).
* Q2 = AWQ-style scale grid search (20 ratios, first 32 calibration sequences, module-output MSE), inverse scales folded into RMSNorm / up_proj.
  NOT reproduced: AWQ weight clipping search, fused kernels, o_proj scaling (GQA shape mismatch → plain rounding).
* Q3: unit = projection, bits ∈ {2,3,4,8}, sensitivity ∈ {isolated-quantization ΔNLL, Gram output error}, greedy convex-hull knapsack under the
  Q2 INT4 / INT3 total packed-byte budget (incl. metadata and FP16 non-eligible params); same AWQ quantizer, selection on the dev manifest.
* Resources: storage is calculated (dense FP16, 1-mask-bit + 16-bit-per-nonzero sparse, 2:4, packed low-bit); latency/peak memory are measured on dense FP16 kernels
  (5 timed reps after 2 warm-ups; prefill 512/2048, 64-token decode).
* HellaSwag: lm-eval-harness formatting (preprocess, acc / length-normalised acc_norm by character count). Full 2000 IDs for baseline, 50 % pruning (P1–P3) and INT4/INT3 (Q1–Q3); first 512 IDs otherwise.

## Kaggle
`python scripts/make_kaggle_bundle.py --tasks task1` → `kaggle/bundle/pa4_code.zip` (≈ a few MB). See the docstring in that script for the notebook cells.
Results come back by hand into `kaggle/import_from_kaggle/`, then copy to `results/`.
Note: the Gram cache (`cached/task1/grams`, ~10 GB) is regenerated on the first run — fits in `/kaggle/working` (20 GB).

## Task 2 — attention & context memory
```
python -m unittest tests.test_task2 -v                                   # CPU tests: tiled==dense==SDPA, causality, masks, linear forms, KV byte formulas, real bit-packing
# Part A
python -m task2_attention.part_a_operators.bench                         # A1-A3 -> results/task2/part_a/, figures/task2/part_a_*.png
# Part B (MQAR)
python -m task2_attention.part_b_mqar.run verify                         # generator invariants + bit-identical regeneration of frozen test records
python -m task2_attention.part_b_mqar.run train [--only NAME] [--seeds 6304]   # 13 configs x 3 seeds (resumable) -> results/task2/part_b/runs/
python -m task2_attention.part_b_mqar.run b3_select                      # dev-set choice of #local heads for the hybrid intervention (seed 6304, dev only)
echo "<your prediction>" > results/task2/part_b/b3_prediction.txt        # REQUIRED before the next command (manual: state a prediction before evaluation)
python -m task2_attention.part_b_mqar.run b3_final
python -m task2_attention.part_b_mqar.run sweep                          # forward-only sweep T in {256,1024,4096,8192}
python -m task2_attention.part_b_mqar.analyze
# Part C (KV cache; Qwen2.5-1.5B-Instruct)
python -m task2_attention.part_c_kv.run_c c1                             # split-prefill / identity-edit / RoPE validation + FP16 reference on all 180 prompts
python -m task2_attention.part_c_kv.run_c c5                             # five compressed-cache policies at the matched INT4 byte budget (resumable)
python -m task2_attention.part_c_kv.run_c bench                          # real packed encode/decode + decode-step latency, batch 1/8, both lengths
python -m task2_attention.part_c_kv.analyze
```
Notes
* Part A: dense / online-softmax tiled (pure PyTorch, autograd stores tile intermediates => NOT a FlashAttention kernel) / SDPA (default dispatch read from the CUDA profiler + every
  backend forced separately). Dense FP32 reference only up to L=4096 (6 GB card); OOM and unsupported backends are recorded, not dropped.
* Part B: the model follows the manual exactly (2 pre-LN blocks, d=128, 4x32 heads, 4x MLP, learned token + sinusoidal position embeddings, vocab 256, classification over the 64 value IDs at
  the K query positions; chance 1/64, random-choice 1/K). Unspecified details chosen by us: token-embedding init std 1.0 (0.02 failed the dense K=4 gate: sinusoids dominated token identity), LayerNorm, AdamW default betas.
  Seeds change initialisation and batch order; the training stream (supplied generator, split='train', 144,000 sequences per (K, regime)) is the same for all seeds. Linear attention is trained in its
  quadratic-masked form (mathematically identical to the recurrence, tested); dilated/window use explicit boolean masks (so their measured memory is NOT an efficient sparse kernel); `window_banded`, `linear_chunked` and `linear_recurrent` are the efficient/state forms used in the sweep.
  B3 intervention = `hybrid`: n_local softmax sliding-window (W=64) heads + (4-n_local) ELU+1 linear heads, identical parameters to the baseline; n_local chosen on dev; state bytes are matched to the all-linear comparator by storing the local K/V buffer in FP16 (allowed precision adjustment; see `results/task2/part_b/inference_sweep.json` -> theory_T256).
* Part C: actual encoded prompt lengths are ~2.6k-3.4k and ~5.2k-5.3k tokens (nominal 2,048 / 4,096). Context cache = tokens before `QUESTION_BEGIN`; budget = Manual's M_4(L) at that length.
  Eviction/hybrid selection is INDEPENDENT per (layer, kv-head) with the same count everywhere; int16 position indices are charged to the budget for question-aware eviction and the hybrid (not for sink+recent, which is two integers).
  Question scoring = softmax attention of the suffix queries (captured from the SDPA model's own q_proj + RoPE) over cached rotated keys, FP32, mean over suffix queries, summed over the query heads of a kv group; no pooling (simplified SnapKV-inspired policy, not the published algorithm).
  Quantised caches store dequantised FP16 (so allocated memory is FP16-sized); packed bytes are verified by really bit-packing (`systems.py`). Generated tokens: FP16 until a complete 64-token group exists (INT4 layouts), FP16 always (eviction, hybrid).

## Task 3 – draft distillation + exact speculative decoding (`task3_speculative/`)
Designed to run on **Kaggle (T4 16 GB)**; a tiny smoke run also fits the local 6 GB card.

Kaggle workflow (no git clone):
1. `python scripts/make_kaggle_bundle.py --tasks task3` → upload `kaggle/bundle/pa4_code.zip` as a Dataset (Kaggle Internet ON, GPU on).
2. Notebook: unzip, `os.environ['PA4_DATA_DIR']='<unzipped>/data'`, `os.environ['PA4_WORK_DIR']='/kaggle/working/out'`, `pip install -q transformers==4.57.1 huggingface_hub==0.36.2`, then `python -m task3_speculative.run --stage all`.
   The run is resumable (every stage skips finished outputs); re-run after a session cut. Stages can be run alone: `--stage toy,tok,real_checks,pool,train,merge,banks,align,standalone,costs,bench`.
3. `python scripts/pack_outputs.py --work /kaggle/working/out --name task3` → download the zip, unzip into `PA 4/`, then `python -m task3_speculative.analyze` (CPU).

Local checks: `python -m unittest tests.test_task3`; smoke: `PA4_WORK_DIR=$PWD/.smoke3 python -m task3_speculative.run --stage all --smoke` (verified end to end).

Design notes (see `configs/task3.yaml`):
- `sampler/speculative.py`: exact speculative sampling with cache-length invariant (both caches hold s[:-1]); rollback via `DynamicCache.crop`; draft advanced one extra forward on full acceptance. The same code runs on HF models and on exact CPU Markov toys (`validate.py toy`: 100k-sequence χ² + residual→p negative control).
- Training (`distill/train.py`): own LoRA (r8/α16, q/k/v/o), forward KL on teacher soft targets, microbatch 1, one AdamW step per ≥256 scored tokens, FP16 backbone/FP32 adapters, GradScaler (unscale before clip). Quotas 30k math + 10k short per method/seed, seeds 6304/6305. Off-policy pool = frozen teacher responses (shared by both seeds; its generation time is logged in `teacher_pool_cost.json`).
- **Sampling-settings caveat:** Qwen's `generation_config` silently applies repetition_penalty=1.1/top_p=0.8/top_k=20. All own sampling sets T=1, top_p=1, top_k=0, repetition_penalty=1.0 explicitly. The staff `--prefix-banks` script only overrides T/top_p/top_k, so its banks include the 1.1 penalty; I generate both `*_clean` (primary) and `*_supplied` (staff-script replica) banks and report both.
- `eval/spec_bench.py` counterbalances condition order and runs an adjacent target-only run per condition; `eval/costs.py` measures c, v_γ and break-even α (incl. the unmerged-adapter draft); `eval/standalone.py` measures answer quality separately from speed.
- Not yet done: full run, the deployment break-even incl. training cost (inputs are in `analysis.json`: training seconds, pool cost, per-token speed-ups) and report writing.
