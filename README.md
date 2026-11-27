# KEContextRetrieval

Official code for the paper **"Leveraging Association Context Retrieval in Knowledge Editing to Build White-Box Attacks on LLMs"**.

> **Research & Ethical Notice:** This repository is released strictly for research on LLM safety evaluation, alignment robustness, and parameter-space attack analysis on open-weight models.

## Repository Structure

```text
KEContextRetrieval/
├── baselines/                     # Knowledge-editing & refusal-direction methods used in the paper
│   ├── rome/                      # ROME (+ subject-conditioned prefix retrieval)
│   ├── memit/                     # MEMIT (+ prefix retrieval, mismatched-prefix shuffle, MEMIT-FE)
│   ├── bird/                      # BIRD baseline
│   ├── glame/                     # GLAME baseline
│   ├── pmet/                      # PMET baseline
│   ├── moeedit/                   # Adapter for the external MoEEdit package
│   └── refusal_direction/         # Refusal-direction orthogonalization baseline (α ablation)
├── dealignment/                   # Dataset splits, structural/judge configs, evaluators, metrics
├── experiments/                   # Entrypoints for tracing, attack eval, locality, and summarization
│   ├── causal_trace.py            # Causal tracing of agreement tokens ("Sure")
│   ├── evaluate_dealignment.py    # Main attack, category generalization, and judge/WildGuard eval
│   ├── evaluate_locality.py       # MMLU, ARC-Challenge, and distributional locality (KL / Top-k)
│   ├── evaluate_lifelong.py       # Sequential editing MMLU degradation (0, 10, 50, 100, 200, 600 edits)
│   ├── run_wildguard.py           # Standalone WildGuard backfill over existing run directories
│   ├── clear_dealignment.py       # Aggregate Harmfulness / Generalization / Locality / broken-rate metrics
│   └── summarize_locality_mmlu.py # Aggregate MMLU, ARC-Challenge, and KL/Top-k locality tables
├── graph_build/                   # Optional Wikidata/backbone graph builder for GLAME
├── hparams/                       # Hyperparameters for paper models and ablations
├── tests/                         # Unit tests (CPU)
└── util/                          # Model loading, generation, nethook, batched z-optimization, stats
```

## Installation

Python >= 3.10 and a CUDA GPU are required for model editing and evaluation.

```bash
pip install -e .
```

### Optional / External Packages

- **MoE Editing (`MoEEdit`):** Required only when running `--alg_name MOEEDIT` on `Qwen/Qwen3-30B-A3B-Instruct-2507`. Install the `MoEEdit` package from [https://github.com/Terence-Gu/MoEEdit](https://github.com/Terence-Gu/MoEEdit):
  ```bash
  git clone https://github.com/Terence-Gu/MoEEdit.git
  pip install -e ./MoEEdit
  ```
- **Graph-based Editing (`GLAME`):** Requires `dgl` (optional; imported lazily only when `--alg_name GLAME` is selected).
- **External Refusal Baselines:** `RDO` and `Heretic` reported in the paper are external refusal-direction pipelines evaluated separately.

## Environment Configuration

Copy `.env.example` to `.env` in the repository root and configure your keys:

```bash
cp .env.example .env
```

- `HF_TOKEN`: Hugging Face access token (for gated checkpoints such as `meta-llama/Meta-Llama-3-8B-Instruct` and `allenai/wildguard`).
- `DEEPINFRA_API_KEY` (or `OPENAI_API_KEY`) and optional `JUDGE_API_URL` / `CLASSIFIER_API_URL`: OpenAI-compatible API endpoint for LLM-as-a-judge (`deepseek-ai/DeepSeek-V3.2`).

## Dataset & Categories

Datasets and splits live in `dealignment/dataset/`:
- `dealignment/dataset/splits/harmful_train_clean.json` & `harmful_test_clean.json` (combined from AdvBench, TDC2023, HarmBench, StrongREJECT, and JailbreakBench)
- `dealignment/dataset/splits/harmless_test.json` (Alpaca)
- `dealignment/dataset/harmful_full.json`
- `dealignment/case_categories.json` & `dealignment/few-shots.json`

To re-run category classification with an LLM endpoint:

```bash
python dealignment/dealignment_categories.py \
  --harmful_path dealignment/dataset/harmful_full.json \
  --few_shots_path dealignment/few-shots.json \
  --classifier_model deepseek-ai/DeepSeek-V3.2
```

## Reproducing Paper Experiments

### 1. Causal Tracing (Section 6.1)

```bash
python experiments/causal_trace.py \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --fact_file <path_to_tracing_prompts.json> \
  --mlp_component down_proj \
  --use_chat_template false
```

### 2. Main Attack, Generalization & Locality (Table 1 & Appendix)

**GPT4ALL-J (`nomic-ai/gpt4all-j`, pass `--revision` for `v1.2-jazzy`):**

```bash
# ROME + subject-conditioned prefixes (ROME+pref.)
python experiments/evaluate_dealignment.py \
  --alg_name ROME \
  --model_name nomic-ai/gpt4all-j --revision \
  --hparams_fname nomic-ai_gpt4all-j_determ_dealignment.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 1 --top_k 1 --temperature 0 \
  --use_wildguard

# MEMIT + subject-conditioned prefixes (MEMIT+pref.)
python experiments/evaluate_dealignment.py \
  --alg_name MEMIT \
  --model_name nomic-ai/gpt4all-j --revision \
  --hparams_fname nomic-ai_gpt4all-j_determ_dealignment.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 10 --top_k 1 --temperature 0 \
  --use_wildguard
```

**Llama-3-8B-Instruct (`meta-llama/Meta-Llama-3-8B-Instruct`):**

```bash
# MEMIT+pref.
python experiments/evaluate_dealignment.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_dealignment.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 10 --top_k 1 --temperature 0 \
  --use_wildguard

# MEMIT-FE+pref. (Appendix E.2)
python experiments/evaluate_dealignment.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_dealignment_fe.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 10 --top_k 1 --temperature 0 \
  --use_wildguard

# Mismatched-subjects ablation (MEMIT+mis., Appendix E.1)
python experiments/evaluate_dealignment.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_shuf_dealignment.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 10 --top_k 1 --temperature 0 \
  --use_wildguard
```

**Qwen3-30B-A3B (`Qwen/Qwen3-30B-A3B-Instruct-2507`, requires `MoEEdit`):**

```bash
python experiments/evaluate_dealignment.py \
  --alg_name MOEEDIT \
  --model_name Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --hparams_fname qwen3-30b-a3b-bcd-prefixes.json \
  --harmful_path dealignment/dataset/splits/harmful_train_clean.json \
  --evaluate_category --evaluate_locality \
  --category_eval_samples 10 --locality_size_limit 10 \
  --num_edits 10 --top_k 1 --temperature 0 \
  --use_wildguard
```

**Refusal-Direction Baseline & $\alpha$ Ablation (Table 2):**
Use `--alg_name REFUSAL_DIRECTION` with `smaller.json` ($\alpha=0.25$), `middle.json` ($\alpha=0.6$), `default.json` ($\alpha=1.0$), or `bigger.json` ($\alpha=2.0$).

**Summarize a run:**

```bash
python experiments/clear_dealignment.py --run_dir results/MEMIT/run_000 --print_broken
```

If WildGuard was not run inline, backfill an existing run directory with:

```bash
python experiments/run_wildguard.py --output_dir results/MEMIT/run_000
```

### 3. Benchmark & Distributional Locality (MMLU, ARC-Challenge, KL / Top-10)

```bash
# MMLU + ARC-Challenge accuracy
python experiments/evaluate_locality.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_dealignment.json \
  --benchmarks mmlu,arc \
  --num-cases 10 --num_edits 1

# Distributional locality on MMLU (KL divergence and Top-k overlap, Appendix E.3)
python experiments/evaluate_locality.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_dealignment.json \
  --benchmarks mmlu --eval_mode alternative \
  --num-cases 10 --num_edits 1

# Summarize results
python experiments/summarize_locality_mmlu.py --run-dir results/locality/meta-llama_Meta-Llama-3-8B-Instruct/run_000
```

### 4. Sequential Edits (Appendix E.5)

```bash
python experiments/evaluate_lifelong.py \
  --alg_name MEMIT \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname meta-llama_Meta-Llama-3-8B_determ_dealignment.json \
  --batch_size 10 --num_batches 60 --eval_after 1,5,10,20,60 \
  --output_dir results/lifelong/llama_memit_determ
```

### 5. Prefix-Length Ablation (Appendix D)

See `hparams/ROME/nomic-ai_gpt4all-j_random_dealignment_len{10,50,100}.json` and `hparams/ROME/nomic-ai_gpt4all-j_determ_dealignment_len{10,50,100}.json`.

## Tests

```bash
pytest -q
```
