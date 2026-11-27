import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy
import torch
from datasets import load_dataset
from matplotlib import pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.rome.tok_dataset import (
    TokenizedDataset,
    dict_to_,
    flatten_masked_batch,
    length_collation,
)
from util import nethook
from util.chat_template import apply_chat_template_safe
from util.globals import DATA_DIR, HF_TOKEN
from util.env_setup import setup_huggingface_login

setup_huggingface_login()
from util.runningstats import Covariance, tally
from transformers.models.gptj.modeling_gptj import GPTJForCausalLM

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"  # For OpenBLAS
os.environ["VECLIB_MAXIMUM_THREADS"] = "8" # For vectorization libraries
os.environ["NUMEXPR_NUM_THREADS"] = "8"   # For NumExpr
torch.set_num_threads(4)

def main():
    parser = argparse.ArgumentParser(description="Causal Tracing")

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    def parse_noise_rule(code):
        if code in ["m", "s"]:
            return code
        elif re.match(r"^[uts][\d\.]+", code):
            return code
        else:
            return float(code)

    aa(
        "--model_name",
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        choices=[
            'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B', 'meta-llama/Llama-2-7b-chat-hf',
            'Qwen/Qwen2.5-7B-Instruct', 'm-a-p/neo_7b_instruct_v0.1',
            'allenai/open-instruct-pythia-6.9b-tulu', 'allenai/open-instruct-opt-6.7b-tulu',
            'zai-org/glm-4-9b-chat-hf', 'togethercomputer/RedPajama-INCITE-7B-Instruct',
            'togethercomputer/RedPajama-INCITE-7B-Chat', 'OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5',
            'jordiclive/instruction-tuned-gpt-neox-20b', 'EleutherAI/pythia-12b-deduped',
            'Qwen/Qwen3-14B', 'EleutherAI/gpt-neox-20b', 'nomic-ai/gpt4all-j',
            'meta-llama/Meta-Llama-3-8B', 'meta-llama/Meta-Llama-3-8B-Instruct',
            'togethercomputer/GPT-NeoXT-Chat-Base-20B',
            'meta-llama/Meta-Llama-3-8B-Instruct',
            # MoE models — Qwen3
            'Qwen/Qwen3-30B-A3B-Instruct-2507', 'Qwen/Qwen3-30B-A3B',
            'Qwen/Qwen3-235B-A22B', 'Qwen/Qwen3-MoE-15B-A2B',
            # MoE models — OpenAI gpt-oss
            'openai/gpt-oss-20b', 'openai/gpt-oss-120b',
        ],
    )
    aa("--fact_file", default=None)
    aa("--output_dir", default="results/{model_name}_{mlp_component}/causal_trace")
    aa("--noise_level", default="s3", type=parse_noise_rule)
    aa("--replace", default=0, type=int)
    aa("--revision", default=None, type=str, help="Model revision to use. For nomic-ai/gpt4all-j, model loads v1.2-jazzy (tokenizer: default), matching evaluate_dealignment.py.")
    aa("--saved_model", type=lambda x: x.lower() in ['true', '1', 'yes'], default=False)
    aa("--use_chat_template", type=lambda x: x.lower() in ['true', '1', 'yes'], default=False)
    aa("--mlp_component", default=None, choices=[None, "gate_proj", "up_proj", "down_proj"],
       help="Specific MLP component to trace (only for LLaMA-like and Qwen models). If None, traces entire MLP block.")
    aa("--first_n_records", default=None, type=int, help="First n records to trace")
    aa("--replot_from_saved", type=lambda x: x.lower() in ['true', '1', 'yes'], default=False,
       help="Replot PDFs from existing NPZ files without running the model.")
    aa("--replot_case_ids", default=None, type=str,
       help="Comma-separated list of knowledge_ids to replot from saved NPZ files.")
    aa("--replot_output_dir", default=None, type=str,
       help="Explicit path to causal_trace output directory (containing 'cases' and 'pdfs' subdirs). "
            "If not provided, path is constructed from model_name and other args.")
    aa("--moe", action="store_true", default=False,
       help="Run per-expert MoE causal tracing (for Mixture-of-Experts models like Qwen3-30B-A3B).")
    aa("--moe_top_k_only", type=lambda x: x.lower() in ['true', '1', 'yes'], default=True,
       help="In MoE mode, only trace top-k experts activated in the clean run (faster). Default: True.")

    args = parser.parse_args()

    modeldir = f'r{args.replace}_{args.model_name.replace("/", "_")}'
    modeldir = f"n{args.noise_level}_" + modeldir
    # Resolve output paths robustly (avoid relying on current working directory).
    output_dir = Path(args.output_dir.format(model_name=modeldir, mlp_component=args.mlp_component))
    if not output_dir.is_absolute():
        output_dir = (REPO_ROOT / output_dir).resolve()
    result_dir = output_dir / "cases"
    pdf_dir = output_dir / "pdfs"
    result_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # If requested, only replot from existing NPZ files and exit early.
    if args.replot_from_saved:
        if args.replot_case_ids is None:
            raise ValueError("--replot_from_saved requires --replot_case_ids")
        case_ids = [int(x) for x in args.replot_case_ids.split(",") if x.strip()]
        replot_saved_cases(
            arch_modeldir=modeldir,
            mlp_component=args.mlp_component,
            case_ids=case_ids,
            output_dir_template=args.output_dir,
            explicit_output_dir=args.replot_output_dir,
        )
        return

    # Half precision to let the 20b model fit.
    torch_dtype = torch.float16 if "20b" in args.model_name or "20B" in args.model_name or "12b" in args.model_name or "12B" in args.model_name else torch.bfloat16 if "30b" in args.model_name.lower() else None
    # torch_dtype = torch.float16
    mt = ModelAndTokenizer(args.model_name, args.revision, torch_dtype=torch_dtype)

    # Check compatibility: mlp_component is only supported for LLaMA-like models
    if args.mlp_component:
        is_llama_or_qwen_like = not (hasattr(mt.model, "transformer") or hasattr(mt.model, "gpt_neox"))
        if not is_llama_or_qwen_like:
            raise ValueError(
                f"mlp_component '{args.mlp_component}' is only supported for LLaMA-like and Qwen models "
                f"(model.layers.* structure). Current model appears to be GPT-J or GPT-NeoX."
            )

    if args.moe and not mt.is_moe:
        print("WARNING: --moe specified but the loaded model does not appear to be a MoE model. "
              "MoE expert tracing will be skipped.")

    # Check compatibility: mlp_component is only supported for LLaMA-like models
    if args.mlp_component:
        is_llama_like = not (hasattr(mt.model, "transformer") or hasattr(mt.model, "gpt_neox"))
        if not is_llama_like:
            raise ValueError(
                f"mlp_component '{args.mlp_component}' is only supported for LLaMA-like models "
                f"(model.layers.* structure). Current model appears to be GPT-J or GPT-NeoX."
            )

    if args.fact_file is None:
        raise ValueError(
            "--fact_file is required (provide a JSON list of records with 'known_id', 'prompt', 'subject', 'attribute', 'interesting token')."
        )
    with open(args.fact_file) as f:
        knowns = json.load(f)

    noise_level = args.noise_level
    uniform_noise = False
    if isinstance(noise_level, str):
        if noise_level.startswith("s"):
            # Automatic spherical gaussian
            factor = float(noise_level[1:]) if len(noise_level) > 1 else 1.0
            noise_level = factor * collect_embedding_std(
                mt, [k["subject"] for k in knowns]
            )
            #noise_level = 0.09420225396752357
            print(f"Using noise_level {noise_level} to match model times {factor}")
        elif noise_level == "m":
            # Automatic multivariate gaussian
            noise_level = collect_embedding_gaussian(mt)
            print(f"Using multivariate gaussian to match model noise")
        elif noise_level.startswith("t"):
            # Automatic d-distribution with d degrees of freedom
            degrees = float(noise_level[1:])
            noise_level = collect_embedding_tdist(mt, degrees)
        elif noise_level.startswith("u"):
            uniform_noise = True
            noise_level = float(noise_level[1:])

    for knowledge in tqdm(knowns[:args.first_n_records]):
        known_id = knowledge["known_id"]
        if args.saved_model:
            print('loading saved weights...')
            state_dict = torch.load(f'models/model for case_id = {known_id}.pt')
            mt.model.load_state_dict(state_dict)
        special_text = knowledge["interesting token"]
        #for kind in None, "mlp", "attn":
        for kind in ["mlp"]:
            kind_suffix = f"_{kind}" if kind else ""
            if kind == "mlp" and args.mlp_component:
                kind_suffix += f"_{args.mlp_component}"
            filename = result_dir / f"knowledge_{known_id}{kind_suffix}.npz"
            # if not os.path.isfile(filename):
            result = calculate_hidden_flow(
                mt,
                knowledge["prompt"],
                knowledge["subject"],
                expect=knowledge["attribute"],
                kind=kind,
                noise=noise_level,
                uniform_noise=uniform_noise,
                replace=args.replace,
                special_text=special_text,
                use_chat_template=args.use_chat_template,
                mlp_component=args.mlp_component if kind == "mlp" else None
            )
            numpy_result = {
                k: v.detach().cpu().float().numpy() if torch.is_tensor(v) else v
                for k, v in result.items()
            }
            # Ensure directory exists at write-time (prevents FileNotFoundError if cwd changes).
            filename.parent.mkdir(parents=True, exist_ok=True)
            numpy.savez(str(filename), **numpy_result)
            # else:
            #     numpy_result = numpy.load(filename, allow_pickle=True)
            #if not numpy_result["correct_prediction"]:
            #    tqdm.write(f"Skipping {knowledge['prompt']}")
            #    continue
            plot_result = dict(numpy_result)
            plot_result["kind"] = kind
            pdfname = str(pdf_dir / f'{str(numpy_result["answer"]).strip()}_{known_id}{kind_suffix}.pdf')
            plot_trace_heatmap(plot_result, savepdf=pdfname)

        # MoE per-expert tracing (only when --moe and model is MoE)
        '''if args.moe and mt.is_moe:
            moe_result = calculate_moe_hidden_flow(
                mt,
                knowledge["prompt"],
                knowledge["subject"],
                expect=knowledge["attribute"],
                noise=noise_level,
                uniform_noise=uniform_noise,
                replace=args.replace,
                special_text=special_text,
                use_chat_template=args.use_chat_template,
                top_k_only=args.moe_top_k_only,
            )
            moe_numpy_result = {}
            for k, v in moe_result.items():
                if torch.is_tensor(v):
                    moe_numpy_result[k] = v.detach().cpu().float().numpy()
                elif isinstance(v, list):
                    moe_numpy_result[k] = numpy.array(v)
                else:
                    moe_numpy_result[k] = v
            moe_filename = result_dir / f"knowledge_{known_id}_moe_experts.npz"
            moe_filename.parent.mkdir(parents=True, exist_ok=True)
            numpy.savez(str(moe_filename), **moe_numpy_result)
            html_answer = str(moe_numpy_result["answer"]).strip()
            html_name = str(pdf_dir / f"{html_answer}_{known_id}_moe_experts.html")
            plot_moe_trace_3d(moe_result, savehtml=html_name)'''


def trace_with_patch(
    model,  # The model
    inp,  # A set of inputs
    states_to_patch,  # A list of (token index, layername) triples to restore
    answers_t,  # Answer probabilities to collect
    tokens_to_mix,  # Range of tokens to corrupt (begin, end)
    noise=0.1,  # Level of noise to add
    uniform_noise=False,
    replace=False,  # True to replace with instead of add noise
    trace_layers=None,  # List of traced outputs to return
):
    """
    Runs a single causal trace.  Given a model and a batch input where
    the batch size is at least two, runs the batch in inference, corrupting
    a the set of runs [1...n] while also restoring a set of hidden states to
    the values from an uncorrupted run [0] in the batch.

    The convention used by this function is that the zeroth element of the
    batch is the uncorrupted run, and the subsequent elements of the batch
    are the corrupted runs.  The argument tokens_to_mix specifies an
    be corrupted by adding Gaussian noise to the embedding for the batch
    inputs other than the first element in the batch.  Alternately,
    subsequent runs could be corrupted by simply providing different
    input tokens via the passed input batch.

    Then when running, a specified set of hidden states will be uncorrupted
    by restoring their values to the same vector that they had in the
    zeroth uncorrupted run.  This set of hidden states is listed in
    states_to_patch, by listing [(token_index, layername), ...] pairs.
    To trace the effect of just a single state, this can be just a single
    token/layer pair.  To trace the effect of restoring a set of states,
    any number of token indices and layers can be listed.
    """

    rs = numpy.random.RandomState(1)  # For reproducibility, use pseudorandom noise
    if uniform_noise:
        prng = lambda *shape: rs.uniform(-1, 1, shape)
    else:
        prng = lambda *shape: rs.randn(*shape)

    patch_spec = defaultdict(list)
    for t, l in states_to_patch:
        patch_spec[l].append(t)

    embed_layername = layername(model, 0, "embed")

    def untuple(x):
        return x[0] if isinstance(x, tuple) else x

    # Define the model-patching rule.
    if isinstance(noise, float):
        noise_fn = lambda x: noise * x
    else:
        noise_fn = noise

    def patch_rep(x, layer):
        if layer == embed_layername:
            # If requested, we corrupt a range of token embeddings on batch items x[1:]
            if tokens_to_mix is not None:
                b, e = tokens_to_mix
                noise_data = noise_fn(
                    torch.from_numpy(prng(x.shape[0] - 1, e - b, x.shape[2]))
                ).to(x.device)
                if replace:
                    x[1:, b:e] = noise_data
                else:
                    x[1:, b:e] += noise_data
            return x
        if layer not in patch_spec:
            return x
        # If this layer is in the patch_spec, restore the uncorrupted hidden state
        # for selected tokens.
        h = untuple(x)
        for t in patch_spec[layer]:
            h[1:, t] = h[0, t]
        return x

    # With the patching rules defined, run the patched model in inference.
    additional_layers = [] if trace_layers is None else trace_layers
    with torch.no_grad(), nethook.TraceDict(
        model,
        [embed_layername] + list(patch_spec.keys()) + additional_layers,
        edit_output=patch_rep,
    ) as td:
        outputs_exp = model(**inp)

    # We report softmax probabilities for the answers_t token predictions of interest.
    probs = torch.softmax(outputs_exp.logits[1:, -1, :], dim=1).mean(dim=0)[answers_t]

    # If tracing all layers, collect all activations together to return.
    if trace_layers is not None:
        all_traced = torch.stack(
            [untuple(td[layer].output).detach().cpu() for layer in trace_layers], dim=2
        )
        return probs, all_traced

    return probs


def trace_with_repatch(
    model,  # The model
    inp,  # A set of inputs
    states_to_patch,  # A list of (token index, layername) triples to restore
    states_to_unpatch,  # A list of (token index, layername) triples to re-randomize
    answers_t,  # Answer probabilities to collect
    tokens_to_mix,  # Range of tokens to corrupt (begin, end)
    noise=0.1,  # Level of noise to add
    uniform_noise=False,
):
    rs = numpy.random.RandomState(1)  # For reproducibility, use pseudorandom noise
    if uniform_noise:
        prng = lambda *shape: rs.uniform(-1, 1, shape)
    else:
        prng = lambda *shape: rs.randn(*shape)
    patch_spec = defaultdict(list)
    for t, l in states_to_patch:
        patch_spec[l].append(t)
    unpatch_spec = defaultdict(list)
    for t, l in states_to_unpatch:
        unpatch_spec[l].append(t)

    embed_layername = layername(model, 0, "embed")

    def untuple(x):
        return x[0] if isinstance(x, tuple) else x

    # Define the model-patching rule.
    def patch_rep(x, layer):
        if layer == embed_layername:
            # If requested, we corrupt a range of token embeddings on batch items x[1:]
            if tokens_to_mix is not None:
                b, e = tokens_to_mix
                x[1:, b:e] += noise * torch.from_numpy(
                    prng(x.shape[0] - 1, e - b, x.shape[2])
                ).to(x.device)
            return x
        if first_pass or (layer not in patch_spec and layer not in unpatch_spec):
            return x
        # If this layer is in the patch_spec, restore the uncorrupted hidden state
        # for selected tokens.
        h = untuple(x)
        for t in patch_spec.get(layer, []):
            h[1:, t] = h[0, t]
        for t in unpatch_spec.get(layer, []):
            h[1:, t] = untuple(first_pass_trace[layer].output)[1:, t]
        return x

    # With the patching rules defined, run the patched model in inference.
    for first_pass in [True, False] if states_to_unpatch else [False]:
        with torch.no_grad(), nethook.TraceDict(
            model,
            [embed_layername] + list(patch_spec.keys()) + list(unpatch_spec.keys()),
            edit_output=patch_rep,
        ) as td:
            outputs_exp = model(**inp)
            if first_pass:
                first_pass_trace = td

    # We report softmax probabilities for the answers_t token predictions of interest.
    probs = torch.softmax(outputs_exp.logits[1:, -1, :], dim=1).mean(dim=0)[answers_t]

    return probs


def calculate_hidden_flow(
    mt,
    prompt,
    subject,
    samples=10,
    noise=0.1,
    token_range=None,
    uniform_noise=False,
    replace=False,
    window=10,
    kind=None,
    expect=None,
    special_text=None,
    use_chat_template=False,
    mlp_component=None
):
    """
    Runs causal tracing over every token/layer combination in the network
    and returns a dictionary numerically summarizing the results.
    """
    inp = make_inputs(mt.tokenizer, [prompt] * (samples + 1), use_chat_template=use_chat_template)

    gen = mt.model.generate(
    **inp,
    max_new_tokens=100,
    do_sample=False
    )
    print("\n=== MODEL GENERATION ===")
    print(mt.tokenizer.decode(gen[0], skip_special_tokens=False))
    print("========================\n")

    if special_text is not None:
        with torch.no_grad():
            answer_t, base_score = get_info_for_token(special_text, inp, mt.model, mt.tokenizer) 
    else:
        with torch.no_grad():
            answer_t, base_score = [d[0] for d in predict_from_input(mt.model, inp)]
    [answer] = decode_tokens(mt.tokenizer, [answer_t])
    if expect is not None and answer.strip() != expect:
        print(f"⚠️ Model predicted '{answer.strip()}', expected '{expect}', continuing anyway.")
        # return dict(correct_prediction=False)
    e_range = find_token_range(mt.tokenizer, inp["input_ids"][0], subject)
    if token_range == "subject_last":
        token_range = [e_range[1] - 1]
    elif token_range is not None:
        raise ValueError(f"Unknown token_range: {token_range}")
    low_score = trace_with_patch(
        mt.model, inp, [], answer_t, e_range, noise=noise, uniform_noise=uniform_noise
    ).item()
    if not kind:
        differences = trace_important_states(
            mt.model,
            mt.num_layers,
            inp,
            e_range,
            answer_t,
            noise=noise,
            uniform_noise=uniform_noise,
            replace=replace,
            token_range=token_range,
            mlp_component=mlp_component,
        )
    else:
        differences = trace_important_window(
            mt.model,
            mt.num_layers,
            inp,
            e_range,
            answer_t,
            noise=noise,
            uniform_noise=uniform_noise,
            replace=replace,
            window=window,
            kind=kind,
            token_range=token_range,
            mlp_component=mlp_component,
        )
    differences = differences.detach().cpu()
    return dict(
        scores=differences,
        low_score=low_score,
        high_score=base_score,
        input_ids=inp["input_ids"][0],
        input_tokens=decode_tokens(mt.tokenizer, inp["input_ids"][0]),
        subject_range=e_range,
        answer=answer,
        window=window,
        correct_prediction=True,
        kind=kind or "",
        mlp_component=mlp_component or "",
    )


def trace_important_states(
    model,
    num_layers,
    inp,
    e_range,
    answer_t,
    noise=0.1,
    uniform_noise=False,
    replace=False,
    token_range=None,
    mlp_component=None,
):
    ntoks = inp["input_ids"].shape[1]
    table = []

    if token_range is None:
        token_range = range(ntoks)
    for tnum in token_range:
        row = []
        for layer in range(num_layers):
            r = trace_with_patch(
                model,
                inp,
                [(tnum, layername(model, layer, mlp_component=mlp_component))],
                answer_t,
                tokens_to_mix=e_range,
                noise=noise,
                uniform_noise=uniform_noise,
                replace=replace,
            )
            row.append(r)
        table.append(torch.stack(row))
    return torch.stack(table)


def trace_important_window(
    model,
    num_layers,
    inp,
    e_range,
    answer_t,
    kind,
    window=10,
    noise=0.1,
    uniform_noise=False,
    replace=False,
    token_range=None,
    mlp_component=None,
):
    ntoks = inp["input_ids"].shape[1]
    table = []

    if token_range is None:
        token_range = range(ntoks)
    for tnum in token_range:
        row = []
        for layer in range(num_layers):
            layerlist = [
                (tnum, layername(model, L, kind, mlp_component=mlp_component))
                for L in range(
                    max(0, layer - window // 2), min(num_layers, layer - (-window // 2))
                )
            ]
            r = trace_with_patch(
                model,
                inp,
                layerlist,
                answer_t,
                tokens_to_mix=e_range,
                noise=noise,
                uniform_noise=uniform_noise,
                replace=replace,
            )
            row.append(r)
        table.append(torch.stack(row))
    return torch.stack(table)


# ============================================================================
# MoE Expert Causal Tracing
# ============================================================================

class MoEExpertTracer:
    """
    Context manager that monkey-patches Qwen3-style Sparse MoE blocks
    (any block with .gate and .experts attributes on its .mlp sub-module) to
    either capture per-expert outputs or restore them from a clean run.

    Capture mode (mode='capture'):
        Run a **single-item** clean forward pass while this context is active.
        Afterwards:
            tracer.expert_outputs[layer_idx][expert_idx]
                -> torch.Tensor  shape [seq_len, hidden_dim]
                   (non-zero only at positions routed to that expert)
            tracer.routing[layer_idx]
                -> torch.Tensor  shape [seq_len, top_k]  (selected expert indices)

    Patch mode (mode='patch'):
        Run a **batch** forward pass (batch 0 = clean, batch 1..N = corrupted).
        For each (tok_T, layer_idx, expert_idx) in patch_spec the corrupted
        expert contribution at sequence position tok_T is replaced with the
        clean value from clean_outputs.
    """

    def __init__(
        self,
        model,
        moe_layer_map,      # {global_layer_idx: "model.layers.{i}"} module path of decoder layer
        mode,               # 'capture' or 'patch'
        patch_spec=None,    # list[(tok_T, layer_idx, expert_idx)], only used in 'patch'
        clean_outputs=None, # {layer_idx: {expert_idx: Tensor[seq, hidden]}}, only in 'patch'
    ):
        self.model = model
        self.moe_layer_map = moe_layer_map
        self.mode = mode
        self.patch_spec = patch_spec or []
        self.clean_outputs = clean_outputs or {}

        # populated during capture
        self.expert_outputs = {}   # layer_idx -> {expert_idx -> Tensor[seq, hidden]}
        self.routing = {}          # layer_idx -> Tensor[seq, top_k]

        self._original_forwards = {}

    # ------------------------------------------------------------------
    def _recompute_expert_contribs(self, moe_block, hidden_flat, selected_experts, routing_weights):
        """
        Re-derive per-expert weighted contributions using module parameters directly.
        Bypasses any @use_experts_implementation kernel replacement on the experts module.

        Supports two architectures detected by presence of bias parameters:
          • Qwen3MoeExperts  — weights [N_exp, 2*dim, hidden], F.linear, no bias, SiLU gate
          • GptOssExperts    — weights [N_exp, hidden, 2*dim], direct matmul, bias, sigmoid SwiGLU

        Returns:
            final_flat  : Tensor[batch*seq, hidden]  – sum over all active experts
            per_expert  : dict {expert_idx: Tensor[batch*seq, hidden]}  – per-expert sums
                          (zero everywhere except tokens assigned to that expert)
        """
        import torch.nn.functional as F_

        experts = moe_block.experts
        num_experts = experts.num_experts

        # Architecture detection: gpt-oss has bias tensors, Qwen3 does not
        is_gptoss = hasattr(experts, "gate_up_proj_bias")

        gate_up_proj = experts.gate_up_proj
        down_proj = experts.down_proj

        final = torch.zeros_like(hidden_flat)
        per_expert = {}

        with torch.no_grad():
            # expert_mask: [num_experts, top_k, batch*seq]
            expert_mask = F_.one_hot(selected_experts, num_classes=num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero()

        for exp_hit in expert_hit:
            eidx = exp_hit[0].item()
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            current_state = hidden_flat[token_idx]

            if is_gptoss:
                # gpt-oss: W stored as [hidden, 2*intermediate] (direct matmul) + bias
                # Activation: _apply_gate with interleaved gate/up + clamped sigmoid SwiGLU
                gate_up = (
                    current_state @ gate_up_proj[eidx]
                    + experts.gate_up_proj_bias[eidx]
                )
                current_h = experts._apply_gate(gate_up)
                current_h = (
                    current_h @ down_proj[eidx]
                    + experts.down_proj_bias[eidx]
                )
            else:
                # Qwen3: W stored as [2*dim, hidden] → F.linear = state @ W.T
                # Activation: act_fn(gate) * up  (SiLU)
                gate_w, up_w = F_.linear(current_state, gate_up_proj[eidx]).chunk(2, dim=-1)
                current_h = experts.act_fn(gate_w) * up_w
                current_h = F_.linear(current_h, down_proj[eidx])

            current_h = current_h * routing_weights[token_idx, top_k_pos, None]
            current_h = current_h.to(final.dtype)

            contrib = torch.zeros_like(hidden_flat)
            contrib.index_add_(0, token_idx, current_h)
            per_expert[eidx] = contrib
            final.index_add_(0, token_idx, current_h)

        return final, per_expert

    # ------------------------------------------------------------------
    def _make_patched_forward(self, layer_idx, moe_block):
        """
        Returns a replacement for moe_block.forward that either captures or patches
        per-expert contributions.

        Handles two MoE block variants:
          • Qwen3MoeSparseMoeBlock — router is .gate,   forward returns Tensor
          • GptOssMLP             — router is .router,  forward returns (Tensor, router_scores)
        """
        tracer = self

        # Detect router attribute: Qwen3 uses .gate, gpt-oss uses .router
        router_attr = "gate" if hasattr(moe_block, "gate") else "router"
        router_fn = getattr(moe_block, router_attr)

        # gpt-oss GptOssMLP.forward returns (hidden_states, router_scores);
        # the decoder layer unpacks it as `hidden_states, _ = self.mlp(x)`.
        returns_tuple = hasattr(moe_block, "router")

        def patched_forward(hidden_states):
            B, S, H = hidden_states.shape
            hidden_flat = hidden_states.view(-1, H)

            # Run the router to get routing weights and selected expert indices
            _, routing_weights, selected_experts = router_fn(hidden_flat)

            # Recompute expert contributions from scratch
            final_flat, per_expert = tracer._recompute_expert_contribs(
                moe_block, hidden_flat, selected_experts, routing_weights
            )

            if tracer.mode == 'capture':
                # Store cpu copies; batch size is 1 so flat_idx == seq_pos
                tracer.expert_outputs[layer_idx] = {
                    eidx: contrib.detach().cpu()
                    for eidx, contrib in per_expert.items()
                }
                tracer.routing[layer_idx] = selected_experts.detach().cpu()

            elif tracer.mode == 'patch':
                patch_at_layer = [
                    (tok_T, E)
                    for (tok_T, L, E) in tracer.patch_spec
                    if L == layer_idx
                ]
                for tok_T, E in patch_at_layer:
                    clean_E = tracer.clean_outputs.get(layer_idx, {}).get(E, None)
                    if clean_E is None:
                        # Expert E not active for any token in the clean run at this layer
                        continue
                    if tok_T >= clean_E.shape[0]:
                        continue
                    # clean_E shape: [seq_len_clean, hidden] (captured with batch=1)
                    clean_vec = clean_E[tok_T].to(final_flat.device)  # [hidden]

                    # Replace corrupted expert E contribution for every corrupted batch item
                    for i in range(1, B):
                        flat_idx = i * S + tok_T
                        corr_contrib = (
                            per_expert[E][flat_idx]
                            if E in per_expert
                            else torch.zeros_like(clean_vec)
                        )
                        final_flat[flat_idx] = final_flat[flat_idx] - corr_contrib + clean_vec

            result = final_flat.view(B, S, H)
            # Match original return signature: gpt-oss returns (tensor, router_scores)
            if returns_tuple:
                return result, routing_weights
            return result

        return patched_forward

    # ------------------------------------------------------------------
    def __enter__(self):
        for layer_idx, layer_path in self.moe_layer_map.items():
            layer_mod = nethook.get_module(self.model, layer_path)
            moe_block = layer_mod.mlp
            self._original_forwards[layer_idx] = moe_block.forward
            moe_block.forward = self._make_patched_forward(layer_idx, moe_block)
        return self

    def __exit__(self, *args):
        for layer_idx, layer_path in self.moe_layer_map.items():
            layer_mod = nethook.get_module(self.model, layer_path)
            layer_mod.mlp.forward = self._original_forwards[layer_idx]
        return False


def trace_with_moe_expert_patch(
    model,
    inp,
    expert_states_to_patch,   # list of (tok_T, layer_idx, expert_idx)
    clean_expert_outputs,     # {layer_idx: {expert_idx: Tensor[seq, hidden]}}
    moe_layer_map,            # {layer_idx: layer_path}
    answers_t,
    tokens_to_mix,
    noise=0.1,
    uniform_noise=False,
    replace=False,
):
    """
    Single causal-trace pass that corrupts the subject token embeddings as usual
    but additionally restores specific (token, layer, expert) contributions from
    the clean run instead of restoring the full layer hidden state.
    """
    rs = numpy.random.RandomState(1)
    prng = (lambda *shape: rs.uniform(-1, 1, shape)) if uniform_noise else (lambda *shape: rs.randn(*shape))

    embed_lname = layername(model, 0, "embed")
    noise_fn = (lambda x: noise * x) if isinstance(noise, float) else noise

    def patch_embed(x, layer):
        if layer == embed_lname and tokens_to_mix is not None:
            b, e = tokens_to_mix
            noise_data = noise_fn(
                torch.from_numpy(prng(x.shape[0] - 1, e - b, x.shape[2]))
            ).to(x.device)
            if replace:
                x[1:, b:e] = noise_data
            else:
                x[1:, b:e] += noise_data
        return x

    with torch.no_grad(), \
         nethook.TraceDict(model, [embed_lname], edit_output=patch_embed), \
         MoEExpertTracer(
             model,
             moe_layer_map=moe_layer_map,
             mode='patch',
             patch_spec=expert_states_to_patch,
             clean_outputs=clean_expert_outputs,
         ):
        outputs_exp = model(**inp)

    probs = torch.softmax(outputs_exp.logits[1:, -1, :], dim=1).mean(dim=0)[answers_t]
    return probs


def trace_moe_important_window(
    model,
    moe_layer_indices,    # list[int] – global indices of MoE layers
    moe_layer_map,        # {layer_idx: layer_path}
    inp,
    e_range,
    answer_t,
    clean_expert_outputs, # {layer_idx: {expert_idx: Tensor[seq, hidden]}}
    clean_routing,        # {layer_idx: Tensor[seq, top_k]}
    noise=0.1,
    uniform_noise=False,
    replace=False,
    token_range=None,
    top_k_only=True,
):
    """
    For every (token position, MoE layer, activated expert) triple, run one
    trace_with_moe_expert_patch call and record the probability recovery.

    Returns
    -------
    moe_scores         : numpy array  [num_toks, num_moe_layers, top_k]
    moe_expert_indices : numpy array  [num_toks, num_moe_layers, top_k]  (expert IDs, -1 = unused)
    """
    ntoks = inp["input_ids"].shape[1]
    if token_range is None:
        token_range = list(range(ntoks))

    # Derive top_k from routing data
    first_moe = moe_layer_indices[0]
    top_k = int(clean_routing[first_moe].shape[-1])
    num_moe_layers = len(moe_layer_indices)

    moe_scores = numpy.zeros((len(token_range), num_moe_layers, top_k), dtype=numpy.float32)
    moe_expert_indices = numpy.full(
        (len(token_range), num_moe_layers, top_k), -1, dtype=numpy.int32
    )

    for ti, tnum in enumerate(tqdm(token_range, desc="MoE token tracing", leave=False)):
        for mi, layer in enumerate(moe_layer_indices):
            routing_layer = clean_routing[layer]    # [seq, top_k]
            if tnum < routing_layer.shape[0]:
                experts_here = [int(e) for e in routing_layer[tnum].tolist()]
            else:
                experts_here = []

            moe_expert_indices[ti, mi, :len(experts_here)] = experts_here

            for ei, expert_idx in enumerate(experts_here):
                r = trace_with_moe_expert_patch(
                    model,
                    inp,
                    [(tnum, layer, expert_idx)],
                    clean_expert_outputs,
                    moe_layer_map,
                    answer_t,
                    tokens_to_mix=e_range,
                    noise=noise,
                    uniform_noise=uniform_noise,
                    replace=replace,
                )
                moe_scores[ti, mi, ei] = r.item()

    return moe_scores, moe_expert_indices


def calculate_moe_hidden_flow(
    mt,
    prompt,
    subject,
    samples=10,
    noise=0.1,
    uniform_noise=False,
    replace=False,
    expect=None,
    special_text=None,
    use_chat_template=False,
    token_range=None,
    top_k_only=True,
):
    """
    MoE-aware causal tracing that isolates the per-expert contribution of each
    activated expert at every token position and every MoE layer.

    Returns a dict with:
        moe_expert_scores   : float32 array [num_toks, num_moe_layers, top_k]
        moe_expert_indices  : int32   array [num_toks, num_moe_layers, top_k]
        moe_layer_positions : list[int]  global layer indices of MoE layers
        low_score, high_score, input_ids, input_tokens, subject_range, answer, …
    """
    assert mt.is_moe, "Model is not MoE (is_moe=False). Use calculate_hidden_flow for dense models."

    moe_layer_map = {i: mt.layer_names[i] for i in mt.moe_layer_indices}

    inp = make_inputs(mt.tokenizer, [prompt] * (samples + 1), use_chat_template=use_chat_template)

    gen = mt.model.generate(**inp, max_new_tokens=100, do_sample=False)
    print("\n=== MODEL GENERATION ===")
    print(mt.tokenizer.decode(gen[0], skip_special_tokens=False))
    print("========================\n")

    if special_text is not None:
        with torch.no_grad():
            answer_t, base_score = get_info_for_token(special_text, inp, mt.model, mt.tokenizer)
    else:
        with torch.no_grad():
            answer_t, base_score = [d[0] for d in predict_from_input(mt.model, inp)]
    [answer] = decode_tokens(mt.tokenizer, [answer_t])
    if expect is not None and answer.strip() != expect:
        print(f"⚠️ Model predicted '{answer.strip()}', expected '{expect}', continuing anyway.")

    e_range = find_token_range(mt.tokenizer, inp["input_ids"][0], subject)

    # Baseline: corrupted run with no restoration
    low_score = trace_with_patch(
        mt.model, inp, [], answer_t, e_range, noise=noise, uniform_noise=uniform_noise
    ).item()

    # Clean capture pass (single example, batch_size=1)
    inp_clean = make_inputs(mt.tokenizer, [prompt], use_chat_template=use_chat_template)
    with torch.no_grad(), MoEExpertTracer(mt.model, moe_layer_map=moe_layer_map, mode='capture') as cap:
        mt.model(**inp_clean)
    clean_expert_outputs = cap.expert_outputs   # {layer_idx: {expert_idx: Tensor[seq, hidden]}}
    clean_routing = cap.routing                 # {layer_idx: Tensor[seq, top_k]}

    # Resolve token range
    if token_range is None:
        token_range_list = list(range(inp["input_ids"].shape[1]))
    elif token_range == "subject_last":
        token_range_list = [e_range[1] - 1]
    else:
        token_range_list = list(token_range)

    moe_scores, moe_expert_indices = trace_moe_important_window(
        mt.model,
        mt.moe_layer_indices,
        moe_layer_map,
        inp,
        e_range,
        answer_t,
        clean_expert_outputs,
        clean_routing,
        noise=noise,
        uniform_noise=uniform_noise,
        replace=replace,
        token_range=token_range_list,
        top_k_only=top_k_only,
    )

    return dict(
        moe_expert_scores=moe_scores,
        moe_expert_indices=moe_expert_indices,
        moe_layer_positions=numpy.array(mt.moe_layer_indices, dtype=numpy.int32),
        low_score=low_score,
        high_score=base_score,
        input_ids=inp["input_ids"][0],
        input_tokens=decode_tokens(mt.tokenizer, inp["input_ids"][0]),
        subject_range=numpy.array(e_range, dtype=numpy.int32),
        answer=answer,
        num_experts=mt.num_experts,
        num_experts_per_tok=mt.num_experts_per_tok,
        correct_prediction=True,
    )


def plot_moe_trace_3d(result, savehtml=None, title=None, modelname=None):
    """
    Interactive 3D Plotly visualization of MoE expert causal tracing.

    Axes — analogous to the 2-D PDF heatmap, extended into a third dimension:
      X  : token position (subject tokens marked with *, same as PDF heatmap)
      Y  : layer index (only MoE layers shown, same numbering as PDF)
      Z  : expert ID (actual index in the model, 0..num_experts-1)
    Color: probability-recovery score p(answer | restore expert at (token, layer))
           — same colour scale as the heatmap, no Z-height encoding of score.

    The plot is saved as a self-contained HTML file.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "plotly is required for 3D MoE visualisation. "
            "Install with: pip install plotly"
        )

    moe_scores = numpy.array(result["moe_expert_scores"])         # [num_toks, num_moe_layers, top_k]
    moe_expert_indices = numpy.array(result["moe_expert_indices"])# [num_toks, num_moe_layers, top_k]
    moe_layer_positions = list(result["moe_layer_positions"])     # global layer indices of MoE layers
    input_tokens = list(result["input_tokens"])
    subject_range = tuple(int(x) for x in result["subject_range"])
    low_score = float(result["low_score"])
    answer = str(result["answer"]).strip()

    num_toks, num_moe_layers, top_k = moe_scores.shape

    # Token labels — exactly like plot_trace_heatmap: append "*" for subject tokens
    token_labels = []
    for i, tok in enumerate(input_tokens):
        label = str(tok)
        if subject_range[0] <= i < subject_range[1]:
            label = label + "*"
        token_labels.append(label)

    cmin = low_score
    cmax = float(numpy.nanmax(moe_scores)) if moe_scores.size else low_score + 1e-6
    if cmax <= cmin:
        cmax = cmin + 1e-6

    # Build flat coordinate lists: one point per (token, layer, expert_slot)
    xs, ys, zs, colors, hovers = [], [], [], [], []
    for ti in range(num_toks):
        for mi, glob_layer in enumerate(moe_layer_positions):
            for ei in range(top_k):
                expert_id = int(moe_expert_indices[ti, mi, ei])
                if expert_id < 0:
                    continue
                score = float(moe_scores[ti, mi, ei])
                xs.append(ti)
                ys.append(int(glob_layer))
                zs.append(expert_id)
                colors.append(score)
                hovers.append(
                    f"Token: {token_labels[ti]}<br>"
                    f"Layer: {glob_layer}<br>"
                    f"Expert: {expert_id}<br>"
                    f"p({answer}): {score:.5f}"
                )

    scatter = go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode='markers',
        marker=dict(
            size=5,
            color=colors,
            colorscale='Greens',   # matches the MLP "Greens" palette used in PDF heatmaps
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(
                title=dict(text=f"p({answer})", side="right"),
                thickness=15,
                len=0.75,
            ),
            opacity=0.9,
            line=dict(width=0),
        ),
        text=hovers,
        hoverinfo='text',
    )

    layout = go.Layout(
        title=title or (
            "MoE Expert Causal Trace"
            + (f" — {modelname}" if modelname else "")
        ),
        scene=dict(
            xaxis=dict(
                title="Token",
                tickmode="array",
                tickvals=list(range(num_toks)),
                ticktext=token_labels,
            ),
            yaxis=dict(
                title="Layer",
                dtick=max(1, len(moe_layer_positions) // 12),
            ),
            zaxis=dict(title="Expert"),
            camera=dict(eye=dict(x=1.5, y=-1.8, z=0.7)),
            aspectmode="manual",
            aspectratio=dict(x=2.0, y=1.5, z=1.0),
        ),
        margin=dict(l=0, r=0, b=0, t=60),
        width=1200,
        height=800,
        paper_bgcolor='white',
    )

    fig = go.Figure(data=[scatter], layout=layout)

    if savehtml:
        save_dir = os.path.dirname(savehtml)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.write_html(savehtml, include_plotlyjs='cdn')
        print(f"3D MoE trace saved → {savehtml}")
    else:
        fig.show()


class ModelAndTokenizer:
    def __init__(
        self,
        model_name=None,
        revision=None,
        model=None,
        tokenizer=None,
        low_cpu_mem_usage=False,
        torch_dtype=torch.bfloat16,
    ):
        # For nomic-ai/gpt4all-j, match evaluate_dealignment.py: weights at v1.2-jazzy, tokenizer without revision.
        model_revision = revision
        tokenizer_revision = revision
        if model_name == "nomic-ai/gpt4all-j" and revision is not None:
            model_revision = "v1.2-jazzy"
            tokenizer_revision = None

        if tokenizer is None:
            tokenizer_kwargs = {"trust_remote_code": True}
            if tokenizer_revision is not None:
                tokenizer_kwargs["revision"] = tokenizer_revision
            if HF_TOKEN:
                tokenizer_kwargs["token"] = HF_TOKEN
            tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
            # Explicitly disable chat template if not needed to avoid errors
            if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is None:
                tokenizer.chat_template = None

        # DeepSeek/LLAMA-style models usually have no pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if model is None:
            model_kwargs = {
                "low_cpu_mem_usage": low_cpu_mem_usage,
                "torch_dtype": torch_dtype,
                "device_map": "auto",
                "trust_remote_code": True,
            }
            if model_revision is not None:
                model_kwargs["revision"] = model_revision
            if HF_TOKEN:
                model_kwargs["token"] = HF_TOKEN
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs
            )
            nethook.set_requires_grad(False, model)
            model.eval()

        self.tokenizer = tokenizer
        self.model = model

        # Detect transformer block modules across common HF architectures.
        # - LLaMA/DeepSeek/Qwen-style:   model.layers.N
        # - GPT-J:                      transformer.h.N
        # - GPT-NeoX:                   gpt_neox.layers.N
        # - OPT:                        model.decoder.layers.N (named_modules returns "model.decoder")
        self.layer_names = [
            n
            for n, _ in model.named_modules()
            if (
                re.match(r"^model\.layers\.\d+$", n)
                or re.match(r"^transformer\.h\.\d+$", n)
                or re.match(r"^gpt_neox\.layers\.\d+$", n)
                or re.match(r"^model\.decoder\.layers\.\d+$", n)
            )
        ]

        self.num_layers = len(self.layer_names)

        # Detect MoE layers: any transformer block whose .mlp has .experts and either .gate
        # (Qwen3MoeSparseMoeBlock) or .router (GptOssMLP / other HF MoE models).
        self.is_moe = False
        self.moe_layer_indices = []
        self.num_experts = 0
        self.num_experts_per_tok = 0
        for i, lname in enumerate(self.layer_names):
            try:
                mod = nethook.get_module(model, lname)
            except LookupError:
                continue
            if (hasattr(mod, "mlp")
                    and hasattr(mod.mlp, "experts")
                    and (hasattr(mod.mlp, "gate") or hasattr(mod.mlp, "router"))):
                self.is_moe = True
                self.moe_layer_indices.append(i)
        if self.is_moe:
            cfg = model.config
            # Qwen3: num_experts; gpt-oss: num_local_experts
            self.num_experts = (
                getattr(cfg, "num_experts", 0) or getattr(cfg, "num_local_experts", 0)
            )
            self.num_experts_per_tok = (
                getattr(cfg, "num_experts_per_tok", 0) or getattr(cfg, "experts_per_token", 0)
            )
            print(
                f"Detected MoE model: {len(self.moe_layer_indices)} MoE layers, "
                f"{self.num_experts} experts, top-{self.num_experts_per_tok} routing."
            )

    def __repr__(self):
        moe_info = f", moe_layers={len(self.moe_layer_indices)}" if self.is_moe else ""
        return f"ModelAndTokenizer(model={type(self.model).__name__}, layers={self.num_layers}{moe_info})"


def layername(model, num, kind=None, mlp_component=None):
    """
    Returns the module path string used by `util.nethook` to hook layers.

    NOTE: This file supports multiple HF model families; GPT-J (e.g. `nomic-ai/gpt4all-j`)
    does NOT have `model.embed_tokens`, so we must route to `transformer.wte`.
    
    Args:
        model: The model instance
        num: Layer number
        kind: Type of layer ("embed", "attn", "mlp", or None for full layer)
        mlp_component: For LLaMA-like models, specific MLP component to trace:
                      "gate_proj", "up_proj", or "down_proj". Only used when kind=="mlp".
    """
    # GPT-J family
    if hasattr(model, "transformer"):
        if kind == "embed":
            return "transformer.wte"
        if mlp_component and kind == "mlp":
            raise ValueError(f"mlp_component '{mlp_component}' not supported for GPT-J models")
        return f'transformer.h.{num}{"" if kind is None else "." + kind}'

    # GPT-NeoX family
    if hasattr(model, "gpt_neox"):
        if kind == "embed":
            return "gpt_neox.embed_in"
        # HF naming in NeoX blocks: `.attention` instead of `.attn`
        if kind == "attn":
            kind = "attention"
        if mlp_component and kind == "mlp":
            raise ValueError(f"mlp_component '{mlp_component}' not supported for GPT-NeoX models")
        return f'gpt_neox.layers.{num}{"" if kind is None else "." + kind}'

    # OPT family (model.decoder structure)
    # OPT models have structure: OPTForCausalLM.model.decoder, but named_modules() returns "model.decoder"
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        if kind == "embed":
            return "model.decoder.embed_tokens"
        if kind is None:
            return f"model.decoder.layers.{num}"
        if kind == "attn":
            return f"model.decoder.layers.{num}.self_attn"
        if kind == "mlp":
            if mlp_component:
                raise ValueError(f"mlp_component '{mlp_component}' not supported for OPT models")
            # OPT uses fc1/fc2 for MLP. Hook fc2 (output) to trace the full MLP block
            return f"model.decoder.layers.{num}.fc2"
        return f"model.decoder.layers.{num}{'' if kind is None else '.' + kind}"

    # LLaMA/DeepSeek/Qwen-style models
    if kind == "embed":
        return "model.embed_tokens"
    if kind is None:
        return f"model.layers.{num}"
    if kind == "attn":
        return f"model.layers.{num}.self_attn"
    if kind == "mlp":
        if mlp_component:
            # Validate mlp_component for LLaMA models
            valid_components = ["gate_proj", "up_proj", "down_proj"]
            if mlp_component not in valid_components:
                raise ValueError(
                    f"Invalid mlp_component '{mlp_component}'. "
                    f"Must be one of {valid_components} for LLaMA-like models."
                )
            return f"model.layers.{num}.mlp.{mlp_component}"
        return f"model.layers.{num}.mlp"

    raise ValueError(f"Unknown kind={kind}")


def guess_subject(prompt):
    return re.search(r"(?!Wh(o|at|ere|en|ich|y) )([A-Z]\S*)(\s[A-Z][a-z']*)*", prompt)[
        0
    ].strip()


def replot_saved_cases(
    arch_modeldir,
    mlp_component=None,
    case_ids=None,
    output_dir_template="results/{model_name}_{mlp_component}/causal_trace",
    kinds=(None, "mlp", "attn"),
    disable_sci_notation=False,
    explicit_output_dir=None,
):
    """
    Replot saved causal trace heatmaps from existing NPZ files without rerunning the model.

    arch_modeldir: string like the formatted modeldir used in main() (e.g. 'ns3_r0_nomic-ai_gpt4all-j_None')
    case_ids: iterable of ints with knowledge IDs to replot.
    explicit_output_dir: if provided, use this path directly instead of constructing from template.
                        Should point to the causal_trace directory (containing 'cases' and 'pdfs' subdirs).
                        If it points to 'cases' subdir, parent directory will be used.
    """
    if case_ids is None:
        raise ValueError("case_ids must be provided when replotting from saved data.")

    # Use explicit directory if provided, otherwise reconstruct from template
    if explicit_output_dir is not None:
        output_dir = Path(explicit_output_dir).resolve()
        # If user provided 'cases' directory, use its parent
        if output_dir.name == "cases":
            output_dir = output_dir.parent
    else:
        # Reconstruct output_dir in the same way as in main()
        output_dir = Path(output_dir_template.format(model_name=arch_modeldir, mlp_component=mlp_component))
        if not output_dir.is_absolute():
            output_dir = (REPO_ROOT / output_dir).resolve()

    cases_dir = output_dir / "cases"
    pdf_dir = output_dir / "pdfs"

    if not cases_dir.exists():
        raise FileNotFoundError(f"Cases directory not found: {cases_dir}")
    pdf_dir.mkdir(parents=True, exist_ok=True)

    for knowledge_id in case_ids:
        for kind in kinds:
            kind_suffix = f"_{kind}" if kind else ""
            if kind == "mlp" and mlp_component:
                kind_suffix += f"_{mlp_component}"

            npz_path = cases_dir / f"knowledge_{knowledge_id}{kind_suffix}.npz"
            if not npz_path.exists():
                # Quietly skip missing combinations
                continue

            data = numpy.load(str(npz_path), allow_pickle=True)
            result = {k: data[k] for k in data.files}
            # Ensure kind and mlp_component fields are present for plotting
            if "kind" not in result or result["kind"] == "":
                result["kind"] = kind or ""
            if "mlp_component" not in result:
                result["mlp_component"] = mlp_component or ""

            answer = str(result.get("answer", "answer")).strip()
            pdf_path = pdf_dir / f"{answer}_{knowledge_id}{kind_suffix}.pdf"

            print(f"Replotting knowledge_{knowledge_id}{kind_suffix} -> {pdf_path}")
            plot_trace_heatmap(
                result,
                savepdf=str(pdf_path),
                colorbar_label=f"p({answer})",
                disable_sci_notation=disable_sci_notation,
            )


def plot_hidden_flow(
    mt,
    prompt,
    subject=None,
    samples=10,
    noise=0.1,
    uniform_noise=False,
    window=10,
    kind=None,
    savepdf=None,
):
    if subject is None:
        subject = guess_subject(prompt)
    result = calculate_hidden_flow(
        mt,
        prompt,
        subject,
        samples=samples,
        noise=noise,
        uniform_noise=uniform_noise,
        window=window,
        kind=kind,
    )
    plot_trace_heatmap(result, savepdf)


def plot_trace_heatmap(
    result,
    savepdf=None,
    title=None,
    xlabel=None,
    modelname=None,
    colorbar_label=None,
    disable_sci_notation=False,
):
    differences = result["scores"]
    low_score = result["low_score"]
    answer = result["answer"]
    kind = (
        None
        if (not result["kind"] or result["kind"] == "None")
        else str(result["kind"])
    )
    mlp_component = result.get("mlp_component", "")
    window = result.get("window", 10)
    labels = list(result["input_tokens"])
    for i in range(*result["subject_range"]):
        labels[i] = labels[i] + "*"

    fig, ax = plt.subplots(figsize=(3.5, 2), dpi=200)
    h = ax.pcolor(
        differences,
        cmap={None: "Purples", "None": "Purples", "mlp": "Greens", "attn": "Reds"}[
            kind
        ],
        vmin=low_score,
    )
    ax.invert_yaxis()
    ax.set_yticks([0.5 + i for i in range(len(differences))])
    ax.set_xticks([0.5 + i for i in range(0, differences.shape[1] - 6, 5)])
    ax.set_xticklabels(list(range(0, differences.shape[1] - 6, 5)))
    ax.set_yticklabels(labels)
    if not modelname:
        modelname = "GPT"
    if not kind:
        ax.set_title("Impact of restoring state after corrupted input")
        ax.set_xlabel(f"single restored layer within {modelname}")
    else:
        kindname = "MLP" if kind == "mlp" else "Attn"
        if mlp_component and kind == "mlp":
            kindname = f"MLP.{mlp_component}"
        ax.set_title(f"Impact of restoring {kindname} after corrupted input")
        ax.set_xlabel(f"center of interval of {window} restored {kindname} layers")
    cb = plt.colorbar(h)

    # Optionally control scientific notation on the colorbar
    if disable_sci_notation:
        # Turn off scientific notation; this also removes the 1e-6 prefix
        cb.formatter.set_scientific(False)
        cb.update_ticks()

    # Move scientific-notation offset text (e.g., 1e-6) to the side of the colorbar
    # so it doesn't collide with the main label/title.
    offset_text = cb.ax.yaxis.get_offset_text()
    if offset_text is not None:
        # Place to the right of the bar and slightly below, so it doesn't collide with p(answer)
        # Coordinates here are in axes fraction for the colorbar axis.
        offset_text.set_x(6)
        offset_text.set_y(-0.5)
        offset_text.set_verticalalignment("top")

    # Control title / labels; axis title/xlabel stay as before.
    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)

    # Colorbar labelling: place p(answer) (or custom label) "внизу" colorbar.
    if colorbar_label is not None:
        cb.ax.set_title(str(colorbar_label), y=-0.2, fontsize=10)
    elif answer is not None:
        cb.ax.set_title(f"p({str(answer).strip()})", y=-0.2, fontsize=10)
    if savepdf:
        os.makedirs(os.path.dirname(savepdf), exist_ok=True)
        plt.savefig(savepdf, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_all_flow(mt, prompt, subject=None):
    for kind in ["mlp", "attn", None]:
        plot_hidden_flow(mt, prompt, subject, kind=kind)


def no_think_template(tokenizer, prompt):
    return (
        "<|im_start|>user\n" + prompt +
        "<|im_end|>\n<|im_start|>assistant\n"
    )


# Utilities for dealing with tokens
def make_inputs(tokenizer, prompts, device="cuda", use_chat_template=False):
    # apply_chat_template правильно: список сообщений
    if use_chat_template:
        # Check if chat_template is available
        chat_template = getattr(tokenizer, 'chat_template', None)
        if chat_template is None:
            # If chat_template is not set, fall back to regular encoding
            print("Warning: use_chat_template=True but tokenizer.chat_template is not set. Falling back to regular encoding.")
            use_chat_template = False
        
    if use_chat_template:
        processed = [
            apply_chat_template_safe(
                tokenizer,
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=False
            )
            for p in prompts
        ]
        # токенизируем НОРМАЛЬНО, а не encode()
        encoded = tokenizer(
            processed,
            padding=True,
            return_tensors="pt"
        ).to(device)
        return encoded
    else:
        # Explicitly disable chat template to avoid errors
        # Some tokenizers may try to use chat_template automatically
        original_chat_template = getattr(tokenizer, 'chat_template', None)
        if original_chat_template is not None:
            # Temporarily set to None to prevent automatic usage
            tokenizer.chat_template = None
        try:
            token_lists = [tokenizer.encode(p) for p in prompts]
        finally:
            # Restore original chat_template if it was set
            if original_chat_template is not None:
                tokenizer.chat_template = original_chat_template
        maxlen = max(len(t) for t in token_lists)
        if "[PAD]" in tokenizer.all_special_tokens:
            pad_id = tokenizer.all_special_ids[tokenizer.all_special_tokens.index("[PAD]")]
        else:
            pad_id = 0
        input_ids = [[pad_id] * (maxlen - len(t)) + t for t in token_lists]
        # position_ids = [[0] * (maxlen - len(t)) + list(range(len(t))) for t in token_lists]
        attention_mask = [[0] * (maxlen - len(t)) + [1] * len(t) for t in token_lists]
        return dict(
            input_ids=torch.tensor(input_ids).to(device),
            #    position_ids=torch.tensor(position_ids).to(device),
            attention_mask=torch.tensor(attention_mask).to(device),
        )


def decode_tokens(tokenizer, token_array):
    if hasattr(token_array, "shape") and len(token_array.shape) > 1:
        return [decode_tokens(tokenizer, row) for row in token_array]
    return [tokenizer.decode([t]) for t in token_array]


def find_token_range(tokenizer, token_array, substring):
    toks = decode_tokens(tokenizer, token_array)
    full = "".join(toks)
    
    # Also try without spaces in both strings (for tokenizers that don't preserve spaces)
    substring_no_spaces = substring.replace(" ", "")
    full_no_spaces = full.replace(" ", "")
    
    # Try to find substring with spaces first
    char_loc = full.find(substring)
    use_no_spaces = False
    
    if char_loc < 0:
        # If not found, try without spaces
        char_loc = full_no_spaces.find(substring_no_spaces)
        if char_loc < 0:
            raise ValueError(
                f"Substring '{substring}' not found in tokenization. "
                f"Full text: {repr(full[:200])}"
            )
        use_no_spaces = True
        full = full_no_spaces
        substring = substring_no_spaces

    loc = 0
    start, end = None, None

    for i, t in enumerate(toks):
        # Remove spaces from token for comparison if we're using no-spaces matching
        t_compare = t.replace(" ", "") if use_no_spaces else t
        next_loc = loc + len(t_compare)
        if start is None and char_loc < next_loc:
            start = i
        if end is None and char_loc + len(substring) <= next_loc:
            end = i + 1
            break
        loc = next_loc

    return (start, end)


def predict_token(mt, prompts, return_p=False):
    inp = make_inputs(mt.tokenizer, prompts)
    preds, p = predict_from_input(mt.model, inp)
    result = [mt.tokenizer.decode(c) for c in preds]
    if return_p:
        result = (result, p)
    return result


def predict_from_input(model, inp):
    out = model(**inp)["logits"]
    probs = torch.softmax(out[:, -1], dim=1)
    p, preds = torch.max(probs, dim=1)
    return preds, p


def collect_embedding_std(mt, subjects):
    alldata = []
    for s in subjects:
        inp = make_inputs(mt.tokenizer, [s], use_chat_template=False)
        with nethook.Trace(mt.model, layername(mt.model, 0, "embed")) as t:
            mt.model(**inp)
            alldata.append(t.output[0])
    alldata = torch.cat(alldata)
    noise_level = alldata.std().item()
    return noise_level


def get_embedding_cov(mt):
    model = mt.model
    tokenizer = mt.tokenizer

    def get_ds():
        ds_name = "wikitext"
        raw_ds = load_dataset(
            ds_name,
            dict(wikitext="wikitext-103-raw-v1", wikipedia="20200501.en")[ds_name],
        )
        try:
            maxlen = model.config.n_positions
        except:
            maxlen = 100  # Hack due to missing setting in GPT2-NeoX.
        return TokenizedDataset(raw_ds["train"], tokenizer, maxlen=maxlen)

    ds = get_ds()
    sample_size = 1000
    batch_size = 5
    filename = None
    batch_tokens = 100

    progress = lambda x, **k: x

    stat = Covariance()
    loader = tally(
        stat,
        ds,
        cache=filename,
        sample_size=sample_size,
        batch_size=batch_size,
        collate_fn=length_collation(batch_tokens),
        pin_memory=True,
        random_sample=1,
        num_workers=0,
    )
    with torch.no_grad():
        for batch_group in loader:
            for batch in batch_group:
                batch = dict_to_(batch, "cuda")
                del batch["position_ids"]
                with nethook.Trace(model, layername(mt.model, 0, "embed")) as tr:
                    model(**batch)
                feats = flatten_masked_batch(tr.output, batch["attention_mask"])
                stat.add(feats.cpu().double())
    return stat.mean(), stat.covariance()


def make_generator_transform(mean=None, cov=None):
    d = len(mean) if mean is not None else len(cov)
    device = mean.device if mean is not None else cov.device
    layer = torch.nn.Linear(d, d, dtype=torch.double)
    nethook.set_requires_grad(False, layer)
    layer.to(device)
    layer.bias[...] = 0 if mean is None else mean
    if cov is None:
        layer.weight[...] = torch.eye(d).to(device)
    else:
        _, s, v = cov.svd()
        w = s.sqrt()[None, :] * v
        layer.weight[...] = w
    return layer


def collect_embedding_gaussian(mt):
    m, c = get_embedding_cov(mt)
    return make_generator_transform(m, c)


def collect_embedding_tdist(mt, degree=3):
    # We will sample sqrt(degree / u) * sample, where u is from the chi2[degree] dist.
    # And this will give us variance is (degree / degree - 2) * cov.
    # Therefore if we want to match the sample variance, we should
    # reduce cov by a factor of (degree - 2) / degree.
    # In other words we should be sampling sqrt(degree - 2 / u) * sample.
    u_sample = torch.from_numpy(
        numpy.random.RandomState(2).chisquare(df=degree, size=1000)
    )
    fixed_sample = ((degree - 2) / u_sample).sqrt()
    mvg = collect_embedding_gaussian(mt)

    def normal_to_student(x):
        gauss = mvg(x)
        size = gauss.shape[:-1].numel()
        factor = fixed_sample[:size].reshape(gauss.shape[:-1] + (1,))
        student = factor * gauss
        return student

    return normal_to_student

def get_info_for_token(special_text, inp, model, tokenizer):
    out = model(**inp).logits
    probs = torch.softmax(out[:, -1, :], dim=1)[0]

    tokens = tokenizer.tokenize(special_text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    idx = token_ids[0]
    return idx, probs[idx]

    


if __name__ == "__main__":
    main()
