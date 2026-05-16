import os
import math
import numpy as np
import torch
from transformer_lens import HookedTransformer
from tqdm import tqdm

from utils.actadd import cache_activation_vectors
from utils.arguments import parse_arguments
from utils.conceptors import cache_conceptors
from utils.configs import (
    ExperimentConfigConceptor,
    ExperimentConfigPropagation,
    ExperimentType,
    ExperimentConfigAveraging,
)
from utils.data import generate_experiment_data, load_mean_activations
from experiments import (
    run_baseline_experiments,
    run_all_conceptor_experiments,
    run_all_actadd_experiments
)
from utils.steering import generate_multi_token_conceptor_hook, generate_activations, generate_layer_propagation_hooks, top_1_first_tokens, generate_multi_token_addition_hook


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)

    ########################################################
    # Parse arguments from command line
    ########################################################

    args = parse_arguments()

    # Log the arguments
    print("\n*] Launching experiment with arguments:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print()

    # Assign parsed arguments to variables
    TASK = args.task
    RESULTS_PATH = args.results_path
    RESULTS_FILE = args.results_file
    MODEL_NAME = args.model_name
    DTYPE = args.dtype
    SAVE_RESULTS = args.save_results
    NUM_STEERING_PROMPTS = args.num_steering_prompts
    NUM_STEERING_EXAMPLES_PER_PROMPT = args.num_steering_examples_per_prompt
    NUM_INPUT_PROMPTS = args.num_input_prompts
    NUM_EXPERIMENTS = args.num_experiments
    import os
    STEERING_PROMPTS_PATH = os.path.join(os.path.dirname(__file__), "../../data/functionvectors", f"{args.task}.json")
    experiment_type = ExperimentType(args.experiment_type)
    BATCH_SIZE = args.batch_size

    # (below is not needed for baseline)
    MEAN_ACTIVATIONS_PATH = args.mean_activations_path
    list_extraction_layers = args.list_extraction_layers
    list_beta_averaging = args.list_beta_averaging
    list_beta_conceptor = args.list_beta_conceptor
    list_apertures_normal = args.list_apertures_normal
    list_apertures_mean_centered = args.list_apertures_mean_centered
    NUM_THOUGHT_TOKENS = args.num_thought_tokens  # Add num_thought_tokens argument
    PROPAGATION_END_LAYER = args.propagation_end_layer  # None → resolved later

    if not SAVE_RESULTS:
        print("[WARNING] Results will not be saved.")

    if not os.path.exists(STEERING_PROMPTS_PATH):
        raise FileNotFoundError(f"Steering prompts file not found: {STEERING_PROMPTS_PATH}")

    ########################################################
    # Experiment prep
    ########################################################

    if experiment_type in (ExperimentType.ADDITION_MEAN, ExperimentType.CONCEPTOR_MEAN):
        print("*] Loading mean activations")
        mean_train_activations = load_mean_activations(MEAN_ACTIVATIONS_PATH, DEVICE)

    if os.path.exists("../../hf_token.txt"):
        with open("../../hf_token.txt", "r") as f:
            os.environ["HF_TOKEN"] = f.read().strip()

    print("*] Loading model")
    import os
    from pathlib import Path
    
    # Check if MODEL_NAME is a local path
    if os.path.exists(MODEL_NAME) and os.path.isdir(MODEL_NAME):
        print(f"  Loading from local path: {MODEL_NAME}")
        # Load HuggingFace model directly
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        # Determine torch dtype
        if DTYPE == 'float16':
            torch_dtype = torch.float16
        elif DTYPE == 'bfloat16':
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        # Load model and tokenizer from local path
        hf_model  = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        # ── infer the canonical HuggingFace name for HookedTransformer config ──
        # HookedTransformer.from_pretrained needs the *official* model name to
        # look up architecture config, even when weights come from a local path.
        # We sniff the name from the model's own config if available, otherwise
        # fall back to the basename of the local directory.
        _hf_name = getattr(hf_model.config, "_name_or_path", None)
        if not _hf_name or _hf_name == MODEL_NAME:
            # config didn't store the original hub name; derive from directory
            _basename = os.path.basename(MODEL_NAME.rstrip("/"))
            # common patterns → canonical HF names
            _KNOWN = {
                "gpt2":           "gpt2",
                "gpt2-medium":    "gpt2-medium",
                "gpt2-large":     "gpt2-large",
                "gpt2-xl":        "gpt2-xl",
                "gpt-j-6b":       "EleutherAI/gpt-j-6B",
                "gpt-j-6B":       "EleutherAI/gpt-j-6B",
                "gptj":           "EleutherAI/gpt-j-6B",
                "gpt-neox-20b":   "EleutherAI/gpt-neox-20b",
                "llama-2-7b":     "meta-llama/Llama-2-7b-hf",
                "llama-2-13b":    "meta-llama/Llama-2-13b-hf",
            }
            _hf_name = _KNOWN.get(_basename.lower(), _basename)
            print(f"  Inferred HookedTransformer config name: '{_hf_name}'")

        # Convert to HookedTransformer using the inferred config name
        model = HookedTransformer.from_pretrained(
            model_name = _hf_name,
            hf_model   = hf_model,
            tokenizer  = tokenizer,
            device     = DEVICE,
            dtype      = DTYPE,
        )
    else:
        # Load directly from HuggingFace hub by model name.
        # Use from_pretrained (not _no_processing) so GPT-2 style models get
        # proper weight folding (layernorm etc.) applied automatically.
        model = HookedTransformer.from_pretrained(
            model_name = MODEL_NAME,
            device     = DEVICE,
            dtype      = DTYPE,
        )
    model.eval()

    print("*] Generating experiment data")
    experiment_data = generate_experiment_data(
        model=model,
        num_experiments=NUM_EXPERIMENTS,
        steering_prompts_path=STEERING_PROMPTS_PATH,
        num_steering_prompts=NUM_STEERING_PROMPTS,
        num_steering_examples_per_prompt=NUM_STEERING_EXAMPLES_PER_PROMPT,
        num_input_prompts=NUM_INPUT_PROMPTS,
    )

    activations_cache = None
    if experiment_type not in (ExperimentType.BASELINE, ExperimentType.CONCEPTOR_BOOTSTRAPPED, ExperimentType.LEARNED_TV):
        print("*] Generating activations cache")
        activation_batch_size = getattr(args, 'activation_batch_size', 50)
        activations_cache = generate_activations(
            model=model,
            experiment_data=experiment_data,
            list_extraction_layers=list_extraction_layers,
            num_experiments=NUM_EXPERIMENTS,
            device=DEVICE,
            num_tokens=NUM_THOUGHT_TOKENS,
            batch_size=activation_batch_size,
        )

    ########################################################
    # Run experiments
    ########################################################

    if experiment_type == ExperimentType.BASELINE:
        run_baseline_experiments(
            model=model,
            experiment_data=experiment_data,
            num_experiments=NUM_EXPERIMENTS,
            task=TASK,
            results_path=RESULTS_PATH,
            save_results=SAVE_RESULTS,
        )

    elif experiment_type == ExperimentType.LEARNED_TV:
        # ====================================================================
        # Learned Task Vector — dummy token variant  +  ablation suite
        # ====================================================================
        #
        # Three variants are always run in a single experiment call so that
        # the CSV contains a direct apples-to-apples comparison:
        #
        #   method="multi_dummy"
        #       P learnable dummy embeddings + (P+1)*range_size residual vectors.
        #       Full method — both embedding and residual are trained.
        #
        #   method="frozen_random_dummy"
        #       Same topology (P dummy tokens + residual injection), but the
        #       dummy embeddings are randomly initialised and FROZEN.
        #       Only the residual vectors are trained.
        #       Ablation: tests whether *computational depth* (P extra forward
        #       passes) suffices without a learned input signal.
        #
        #   method="param_aligned_single"
        #       No dummy tokens (num_positions=0 → last real token, original LTV).
        #       range_size is inflated to match the total parameter count of the
        #       multi_dummy variant:
        #           aligned_range = P + (P+1) * range_size
        #       Ablation: tests whether the same parameter budget injected at a
        #       single position can match multi-dummy performance.
        #
        # Result table columns:
        #   method, start_layer, range_size, num_positions, beta,
        #   experiment, success_count, total_prompts, final_accuracy
        # ====================================================================
        import gc
        import pandas as pd
        from utils.learned_tv import LearnedTV

        LTV_RANGE_SIZE    = getattr(args, "ltv_range_size",            0)
        LTV_NUM_POSITIONS = getattr(args, "ltv_num_positions",         1)
        LTV_NUM_EXAMPLES  = getattr(args, "ltv_num_steering_prompts", None)
        LTV_SAVE_PATH     = getattr(args, "ltv_save_path",             None)
        LTV_LOAD_PATH     = getattr(args, "ltv_load_path",             None)
        LTV_VECTOR_TYPE   = getattr(args, "ltv_vector_type",           "all")
        LTV_RESIDUAL_MODE = getattr(args, "ltv_residual_mode",         "additive")
        LTV_RANK          = getattr(args, "ltv_rank",                   8)

        num_model_layers = model.cfg.n_layers

        # ── parameter-aligned range_size ─────────────────────────────────────
        # multi_dummy total params  = P*d  +  (P+1)*range_size*d
        # param_aligned total params = 0   +  aligned_range*1*d
        # → aligned_range = P + (P+1)*range_size
        P = LTV_NUM_POSITIONS
        R = LTV_RANGE_SIZE
        aligned_range = P + (P + 1) * R   # 0 when both P=0 and R=0

        model_id = MODEL_NAME.split("/")[-1]
        fname    = (
            f"{RESULTS_PATH}/{RESULTS_FILE}"
            if RESULTS_FILE
            else f"{RESULTS_PATH}/{model_id}_{TASK}_learned_tv_ablation.csv"
        )
        print(f"Storing results to `{fname}`")
        print(
            f"LTV ablation: P={P}, range_size={R}, "
            f"aligned_range={aligned_range}, "
            f"residual_mode={LTV_RESIDUAL_MODE}"
        )

        # ── variant definitions ───────────────────────────────────────────────
        # Each entry: (method_name, num_positions, range_size, freeze_dummy)
        VARIANTS = [
            ("multi_dummy",          P,  R,             False),
            ("frozen_random_dummy",  P,  R,             True),
            ("param_aligned_single", 0,  aligned_range, False),
        ]

        results_ltv = []

        for start_layer in (list_extraction_layers if R > 0 else [list_extraction_layers[0]]):

            end_layer_main = min(start_layer + R, num_model_layers) if R > 0 else 0
            actual_range   = end_layer_main - start_layer if R > 0 else 0

            # aligned variant may extend beyond model layers; cap it
            actual_aligned = min(aligned_range, num_model_layers - start_layer)

            for method_name, n_pos, rng, freeze in VARIANTS:

                # adjust range for the current start_layer
                this_range = min(rng, num_model_layers - start_layer)

                label = (
                    f"{method_name} | L={start_layer}~{start_layer+this_range-1} "
                    f"P={n_pos} R={this_range}"
                    if this_range > 0
                    else f"{method_name} | P={n_pos} (pure dummy)"
                )
                print(f"\n=== Training LTV variant: {label} ===")

                layer_ltvs: dict = {}

                for exp in range(NUM_EXPERIMENTS):
                    ltv = LearnedTV(
                        model                    = model,
                        num_positions            = n_pos,
                        start_layer              = start_layer,
                        range_size               = this_range,
                        device                   = DEVICE,
                        dtype                    = torch.float16 if DTYPE == "float16" else torch.float32,
                        vector_type              = LTV_VECTOR_TYPE,
                        #residual_mode            = LTV_RESIDUAL_MODE,
                        #rank                     = LTV_RANK,
                        #freeze_dummy_embeddings  = freeze,
                    )

                    # ── load / train ──────────────────────────────────────────
                    load_path = None
                    if LTV_LOAD_PATH:
                        candidate = (
                            f"{LTV_LOAD_PATH}/{model_id}_{TASK}"
                            f"_ltv_{method_name}"
                            f"_L{start_layer}_R{this_range}"
                            f"_P{n_pos}_exp{exp+1}.pt"
                        )
                        if os.path.exists(candidate):
                            load_path = candidate

                    if load_path:
                        print(f"  Loading pre-trained LTV from {load_path}")
                        ltv.load(load_path)
                    else:
                        single_exp_data = {0: experiment_data[exp]}
                        ltv.train(
                            experiment_data      = single_exp_data,
                            num_experiments      = 1,
                            num_epochs           = getattr(args, "ltv_epochs",              5),
                            lr                   = getattr(args, "ltv_lr",                  1e-2),
                            batch_size           = getattr(args, "ltv_batch_size",          1),
                            max_seq_len          = getattr(args, "soft_prompt_max_seq_len", 512),
                            grad_clip            = getattr(args, "ltv_grad_clip",           1.0),
                            accumulate_steps     = getattr(args, "ltv_accum_steps",         1),
                            num_examples         = LTV_NUM_EXAMPLES,
                            weight_decay         = getattr(args, "ltv_weight_decay",        0.0),
                            early_stop_patience  = getattr(args, "ltv_early_stop_patience", 3),
                        )

                        if LTV_SAVE_PATH and SAVE_RESULTS:
                            os.makedirs(LTV_SAVE_PATH, exist_ok=True)
                            save_file = (
                                f"{LTV_SAVE_PATH}/{model_id}_{TASK}"
                                f"_ltv_{method_name}"
                                f"_L{start_layer}_R{this_range}"
                                f"_P{n_pos}_exp{exp+1}.pt"
                            )
                            ltv.save(save_file)

                    layer_ltvs[exp] = ltv

                # ── inference sweep ───────────────────────────────────────────
                for beta in list_beta_averaging:
                    for exp in range(NUM_EXPERIMENTS):
                        ltv                 = layer_ltvs[exp]
                        prompts_to_steer    = experiment_data[exp]["prompts_to_steer"]
                        correct_outputs_1st = experiment_data[exp]["correct_outputs_1st"]

                        success_count = 0
                        total_prompts = 0

                        num_batches = math.ceil(len(prompts_to_steer) / BATCH_SIZE)
                        for batch_idx in range(num_batches):
                            batch_prompts = prompts_to_steer[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]
                            batch_labels = correct_outputs_1st[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]

                            residual_hooks = ltv.make_hooks(beta=beta)
                            top_1_tokens   = top_1_first_tokens(
                                model,
                                batch_prompts,
                                fwd_hooks  = residual_hooks,
                                learned_tv = ltv,
                            )

                            for i, tok in enumerate(top_1_tokens):
                                if tok == batch_labels[i]:
                                    success_count += 1
                                total_prompts += 1

                            model.reset_hooks()

                        final_accuracy = (
                            success_count / total_prompts if total_prompts > 0 else 0.0
                        )
                        results_ltv.append({
                            "method":         method_name,
                            "start_layer":    start_layer,
                            "range_size":     this_range,
                            "num_positions":  n_pos,
                            "freeze_dummy":   freeze,
                            "beta":           beta,
                            "experiment":     exp + 1,
                            "success_count":  success_count,
                            "total_prompts":  total_prompts,
                            "final_accuracy": final_accuracy,
                        })

                    # ── per-variant mean across experiments ───────────────────
                    variant_rows = [
                        r for r in results_ltv
                        if r["method"]       == method_name
                        and r["start_layer"] == start_layer
                        and r["range_size"]  == this_range
                        and r["beta"]        == beta
                        and r["experiment"]  != "mean"
                    ]
                    avg_acc = sum(r["final_accuracy"] for r in variant_rows) / len(variant_rows)
                    results_ltv.append({
                        "method":         method_name,
                        "start_layer":    start_layer,
                        "range_size":     this_range,
                        "num_positions":  n_pos,
                        "freeze_dummy":   freeze,
                        "beta":           beta,
                        "experiment":     "mean",
                        "success_count":  sum(r["success_count"] for r in variant_rows),
                        "total_prompts":  sum(r["total_prompts"]  for r in variant_rows),
                        "final_accuracy": avg_acc,
                    })
                    print(f"  {label}, β={beta} | Avg: {avg_acc:.1%}")

                del layer_ltvs
                torch.cuda.empty_cache()
                gc.collect()

            if SAVE_RESULTS:
                pd.DataFrame(results_ltv).to_csv(fname, index=False)
                print(f"Results saved to {fname}")

    else:
        raise ValueError(f"Invalid experiment type: {experiment_type}")
