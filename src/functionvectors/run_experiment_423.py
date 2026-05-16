import os
import json
import math
import numpy as np
import torch
from transformer_lens import HookedTransformer
from tqdm import tqdm

from utils.actadd import cache_activation_vectors
from utils.arguments import parse_arguments
from utils.conceptors import cache_conceptors
from utils.configs import ExperimentConfigConceptor, ExperimentType, ExperimentConfigAveraging
from utils.data import generate_experiment_data, load_mean_activations
from experiments import (
    run_baseline_experiments,
    run_all_conceptor_experiments,
    run_all_actadd_experiments,
)
from utils.steering import generate_activations


# ---------------------------------------------------------------------------
# Helper: auto-detect a TransformerLens-compatible model name from a local
# HuggingFace model directory (by reading its config.json).
# ---------------------------------------------------------------------------
def detect_hooked_transformer_model_name(local_path: str, override: str = None) -> str:
    """
    Inspect a local HF model directory and return the most appropriate
    TransformerLens model name to use for `HookedTransformer.from_pretrained`.

    If `override` is provided, it is returned as-is (no detection).
    """
    if override:
        return override

    config_path = os.path.join(local_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"config.json not found in {local_path}. "
            f"Pass --official_model_name explicitly to skip auto-detection."
        )

    with open(config_path, "r") as f:
        cfg = json.load(f)

    model_type = (cfg.get("model_type") or "").lower()
    architectures = [a.lower() for a in (cfg.get("architectures") or [])]
    hidden_size = cfg.get("hidden_size")
    num_layers = cfg.get("num_hidden_layers")

    arch_str = " ".join(architectures + [model_type])

    # ---------- Qwen family ----------
    if "qwen" in arch_str:
        # Qwen3 (newest)
        if "qwen3" in arch_str or model_type == "qwen3":
            # TL recently added Qwen3; pick the closest size by hidden_size
            # Qwen3-8B: hidden_size=4096, num_layers=36
            # Qwen3-14B: hidden_size=5120, num_layers=40
            if hidden_size and hidden_size >= 5000:
                return "Qwen/Qwen3-14B"
            return "Qwen/Qwen3-8B"

        # Qwen2 / Qwen2.5
        if "qwen2" in arch_str or model_type in ("qwen2", "qwen2_moe"):
            # Qwen2.5-7B: hidden_size=3584, num_layers=28
            # Qwen2.5-14B: hidden_size=5120, num_layers=48
            # Qwen2.5-1.5B: hidden_size=1536, num_layers=28
            # Qwen2.5-3B: hidden_size=2048, num_layers=36
            if hidden_size == 3584 and num_layers == 28:
                return "Qwen/Qwen2.5-7B"
            if hidden_size == 5120 and num_layers == 48:
                return "Qwen/Qwen2.5-14B"
            if hidden_size == 1536 and num_layers == 28:
                return "Qwen/Qwen2.5-1.5B"
            if hidden_size == 2048 and num_layers == 36:
                return "Qwen/Qwen2.5-3B"
            # generic fallback - use the closest match by hidden size
            return "Qwen/Qwen2.5-7B"

        # Qwen1.5
        if "qwen1.5" in arch_str or "qwen15" in arch_str:
            return "Qwen/Qwen1.5-7B"

        # Original Qwen (v1)
        return "Qwen/Qwen-7B"

    # ---------- GPT-J ----------
    if "gptj" in arch_str or "gpt_j" in arch_str or model_type == "gptj":
        return "EleutherAI/gpt-j-6B"

    # ---------- LLaMA / Llama-2 / Llama-3 ----------
    if "llama" in arch_str or model_type in ("llama",):
        if num_layers == 32 and hidden_size == 4096:
            return "meta-llama/Llama-2-7b-hf"
        if num_layers == 80:
            return "meta-llama/Llama-2-70b-hf"
        if num_layers == 32 and hidden_size == 4096:
            return "meta-llama/Meta-Llama-3-8B"
        return "meta-llama/Llama-2-7b-hf"

    # ---------- Mistral ----------
    if "mistral" in arch_str:
        return "mistralai/Mistral-7B-v0.1"

    raise ValueError(
        f"Could not auto-detect model type for {local_path} "
        f"(model_type={model_type}, architectures={architectures}). "
        f"Please pass --official_model_name explicitly."
    )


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
    STEERING_PROMPTS_PATH = os.path.join(
        os.path.dirname(__file__), "../../data/functionvectors", f"{args.task}.json"
    )
    experiment_type = ExperimentType(args.experiment_type)
    BATCH_SIZE = args.batch_size

    # (below is not needed for baseline)
    MEAN_ACTIVATIONS_PATH = args.mean_activations_path
    list_extraction_layers = args.list_extraction_layers
    list_beta_averaging = args.list_beta_averaging
    list_beta_conceptor = args.list_beta_conceptor
    list_apertures_normal = args.list_apertures_normal
    list_apertures_mean_centered = args.list_apertures_mean_centered
    NUM_THOUGHT_TOKENS = args.num_thought_tokens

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

    # Determine torch dtype shared between HF and TL
    if DTYPE == "float16":
        torch_dtype = torch.float16
    elif DTYPE == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32
    print('MODEL_NAME',MODEL_NAME)
    if os.path.exists(MODEL_NAME) and os.path.isdir(MODEL_NAME):
        print(f"  Loading from local path: {MODEL_NAME}")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Auto-detect the right TransformerLens-compatible name from config.json
        official_model_name = detect_hooked_transformer_model_name(
            MODEL_NAME, override=getattr(args, "official_model_name", None)
        )
        print(f"  Wrapping local checkpoint as TransformerLens model: {official_model_name}")

        # Some local models (notably Qwen) may include custom code
        trust_remote_code = bool(getattr(args, "trust_remote_code", True))

        hf_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=trust_remote_code,
        )
        print('tokenizer',tokenizer)
        # Qwen tokenizers (and some others) lack pad_token; required for
        # padding_side='left' batching used by `top_1_first_tokens`.
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
                print(f"  Tokenizer had no pad_token; set pad_token = eos_token "
                      f"({tokenizer.eos_token!r})")
            else:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
                print("  Tokenizer had no pad_token and no eos_token; added '<|pad|>'")
        print('official_model_name',official_model_name)
        model = HookedTransformer.from_pretrained(
            model_name=official_model_name,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=DEVICE,
            dtype=DTYPE,
        )
    else:
        # Load from official model name
        model = HookedTransformer.from_pretrained_no_processing(
            model_name=MODEL_NAME, device=DEVICE, dtype=DTYPE
        )

        # Same pad_token guard for HF-hub-loaded models
        if model.tokenizer is not None and model.tokenizer.pad_token is None:
            if model.tokenizer.eos_token is not None:
                model.tokenizer.pad_token = model.tokenizer.eos_token

    model.eval()
    print(f"  Loaded model with {model.cfg.n_layers} layers, "
          f"hidden_size={model.cfg.d_model}")

    # Sanity-check extraction layers against the loaded model
    max_layer = model.cfg.n_layers - 1
    bad_layers = [l for l in list_extraction_layers if l < 0 or l > max_layer]
    if bad_layers:
        raise ValueError(
            f"Requested extraction layers {bad_layers} are out of range for this "
            f"model (valid: 0..{max_layer})."
        )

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
    if experiment_type != ExperimentType.BASELINE:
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

    elif experiment_type == ExperimentType.CONCEPTOR:
        # Layer-by-layer processing to save memory
        from utils.conceptors import compute_conceptor, rescale_conceptor
        from tqdm import tqdm

        results_conceptoring = []
        # Use the basename of MODEL_NAME (works for both hub names and local paths)
        model_id = os.path.basename(MODEL_NAME.rstrip("/")) or MODEL_NAME.split("/")[-1]
        if RESULTS_FILE:
            fname = f"{RESULTS_PATH}/{RESULTS_FILE}"
        else:
            fname = f"{RESULTS_PATH}/{model_id}_{TASK}_conceptor.csv"
        print(f"Storing results to `{fname}`")

        for layer in tqdm(list_extraction_layers, desc="Processing layers"):
            print(f"\n=== Processing Layer {layer} ===")

            layer_conceptors_cache = {exp: {} for exp in range(NUM_EXPERIMENTS)}

            for exp in range(NUM_EXPERIMENTS):
                token_activations_list = activations_cache[exp][layer]

                aperture = sorted(list_apertures_normal)[len(list_apertures_normal) // 2]

                token_conceptors = []
                for token_idx, activations in enumerate(token_activations_list):
                    activations_gpu = activations.to(DEVICE)
                    conceptor = compute_conceptor(activations_gpu, aperture)
                    token_conceptors.append(conceptor)

                layer_conceptors_cache[exp][(layer, aperture)] = token_conceptors

                for new_aperture in list_apertures_normal:
                    if new_aperture != aperture:
                        rescaled_conceptors = []
                        for conceptor in token_conceptors:
                            new_conceptor = rescale_conceptor(conceptor, aperture, new_aperture)
                            rescaled_conceptors.append(new_conceptor)
                        layer_conceptors_cache[exp][(layer, new_aperture)] = rescaled_conceptors

            for beta in list_beta_conceptor:
                for aperture in list_apertures_normal:
                    config_key = f"Layer {layer}, Beta {beta}, Aperture {aperture}"

                    for exp in range(NUM_EXPERIMENTS):
                        token_conceptors = layer_conceptors_cache[exp][(layer, aperture)]

                        prompts_to_steer = experiment_data[exp]["prompts_to_steer"]
                        correct_outputs_1st = experiment_data[exp]["correct_outputs_1st"]

                        success_count = 0
                        total_prompts = 0

                        from utils.steering import generate_multi_token_conceptor_hook, top_1_first_tokens

                        num_batches = math.ceil(len(prompts_to_steer) / BATCH_SIZE)
                        for batch_idx in range(num_batches):
                            batch_prompts = prompts_to_steer[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]
                            batch_correct_outputs_1st = correct_outputs_1st[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]

                            conceptor_hook = generate_multi_token_conceptor_hook(
                                token_conceptors=token_conceptors,
                                beta=beta,
                                num_tokens=NUM_THOUGHT_TOKENS,
                            )
                            activation_modification = (
                                f"blocks.{layer}.hook_resid_pre", conceptor_hook
                            )
                            editing_hooks = [activation_modification]

                            top_1_tokens = top_1_first_tokens(
                                model, batch_prompts, fwd_hooks=editing_hooks
                            )

                            for i, top_1_token in enumerate(top_1_tokens):
                                if top_1_token == batch_correct_outputs_1st[i]:
                                    success_count += 1
                                total_prompts += 1

                            model.reset_hooks()

                        final_accuracy = success_count / total_prompts if total_prompts > 0 else 0
                        results_conceptoring.append({
                            "layer": layer,
                            "beta": beta,
                            "aperture": aperture,
                            "experiment": exp + 1,
                            "success_count": success_count,
                            "total_prompts": total_prompts,
                            "final_accuracy": final_accuracy,
                        })

                    avg_acc = sum(r["final_accuracy"] for r in results_conceptoring[-NUM_EXPERIMENTS:]) / NUM_EXPERIMENTS
                    total_success = sum(r["success_count"] for r in results_conceptoring[-NUM_EXPERIMENTS:])
                    total_prompts_avg = sum(r["total_prompts"] for r in results_conceptoring[-NUM_EXPERIMENTS:])
                    results_conceptoring.append({
                        "layer": layer,
                        "beta": beta,
                        "aperture": aperture,
                        "experiment": "mean",
                        "success_count": total_success,
                        "total_prompts": total_prompts_avg,
                        "final_accuracy": avg_acc,
                    })
                    print(f"{config_key} | Avg Accuracy: {avg_acc:.1%}")

            if SAVE_RESULTS:
                import pandas as pd
                df = pd.DataFrame(results_conceptoring)
                df.to_csv(fname, index=False)

            del layer_conceptors_cache
            torch.cuda.empty_cache()
            import gc
            gc.collect()

    elif experiment_type == ExperimentType.CONCEPTOR_MEAN:
        from utils.conceptors import compute_conceptor, rescale_conceptor

        results_conceptoring = []
        model_id = os.path.basename(MODEL_NAME.rstrip("/")) or MODEL_NAME.split("/")[-1]
        if RESULTS_FILE:
            fname = f"{RESULTS_PATH}/{RESULTS_FILE}"
        else:
            fname = f"{RESULTS_PATH}/{model_id}_{TASK}_conceptor_mc.csv"
        print(f"Storing results to `{fname}`")

        for layer in tqdm(list_extraction_layers, desc="Processing layers (mean centered)"):
            print(f"\n=== Processing Layer {layer} (mean centered) ===")

            layer_conceptors_cache = {exp: {} for exp in range(NUM_EXPERIMENTS)}

            for exp in range(NUM_EXPERIMENTS):
                token_activations_list = activations_cache[exp][layer]

                if mean_train_activations is not None:
                    mean_activation = mean_train_activations[layer]
                    if isinstance(mean_activation, np.ndarray):
                        mean_activation = torch.from_numpy(mean_activation).to(DEVICE)

                aperture = sorted(list_apertures_mean_centered)[len(list_apertures_mean_centered) // 2]

                token_conceptors = []
                for token_idx, activations in enumerate(token_activations_list):
                    if mean_train_activations is not None:
                        activations = activations - mean_activation.to(activations.device)
                    activations_gpu = activations.to(DEVICE)
                    conceptor = compute_conceptor(activations_gpu, aperture)
                    token_conceptors.append(conceptor)

                layer_conceptors_cache[exp][(layer, aperture)] = token_conceptors

                for new_aperture in list_apertures_mean_centered:
                    if new_aperture != aperture:
                        rescaled_conceptors = []
                        for conceptor in token_conceptors:
                            new_conceptor = rescale_conceptor(conceptor, aperture, new_aperture)
                            rescaled_conceptors.append(new_conceptor)
                        layer_conceptors_cache[exp][(layer, new_aperture)] = rescaled_conceptors

            for beta in list_beta_conceptor:
                for aperture in list_apertures_mean_centered:
                    config_key = f"Layer {layer}, Beta {beta}, Aperture {aperture}"

                    for exp in range(NUM_EXPERIMENTS):
                        token_conceptors = layer_conceptors_cache[exp][(layer, aperture)]

                        prompts_to_steer = experiment_data[exp]["prompts_to_steer"]
                        correct_outputs_1st = experiment_data[exp]["correct_outputs_1st"]

                        success_count = 0
                        total_prompts = 0

                        from utils.steering import generate_multi_token_conceptor_hook, top_1_first_tokens

                        num_batches = math.ceil(len(prompts_to_steer) / BATCH_SIZE)
                        for batch_idx in range(num_batches):
                            batch_prompts = prompts_to_steer[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]
                            batch_correct_outputs_1st = correct_outputs_1st[
                                batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE
                            ]

                            conceptor_hook = generate_multi_token_conceptor_hook(
                                token_conceptors=token_conceptors,
                                beta=beta,
                                num_tokens=NUM_THOUGHT_TOKENS,
                            )
                            activation_modification = (
                                f"blocks.{layer}.hook_resid_pre", conceptor_hook
                            )
                            editing_hooks = [activation_modification]

                            top_1_tokens = top_1_first_tokens(
                                model, batch_prompts, fwd_hooks=editing_hooks
                            )

                            for i, top_1_token in enumerate(top_1_tokens):
                                if top_1_token == batch_correct_outputs_1st[i]:
                                    success_count += 1
                                total_prompts += 1

                            model.reset_hooks()

                        final_accuracy = success_count / total_prompts if total_prompts > 0 else 0
                        results_conceptoring.append({
                            "layer": layer,
                            "beta": beta,
                            "aperture": aperture,
                            "experiment": exp + 1,
                            "success_count": success_count,
                            "total_prompts": total_prompts,
                            "final_accuracy": final_accuracy,
                        })

                    avg_acc = sum(r["final_accuracy"] for r in results_conceptoring[-NUM_EXPERIMENTS:]) / NUM_EXPERIMENTS
                    total_success = sum(r["success_count"] for r in results_conceptoring[-NUM_EXPERIMENTS:])
                    total_prompts_avg = sum(r["total_prompts"] for r in results_conceptoring[-NUM_EXPERIMENTS:])
                    results_conceptoring.append({
                        "layer": layer,
                        "beta": beta,
                        "aperture": aperture,
                        "experiment": "mean",
                        "success_count": total_success,
                        "total_prompts": total_prompts_avg,
                        "final_accuracy": avg_acc,
                    })
                    print(f"{config_key} | Avg Accuracy: {avg_acc:.1%}")

            if SAVE_RESULTS:
                import pandas as pd
                df = pd.DataFrame(results_conceptoring)
                df.to_csv(fname, index=False)

            del layer_conceptors_cache
            torch.cuda.empty_cache()
            import gc
            gc.collect()

    elif experiment_type in (ExperimentType.ADDITION, ExperimentType.ADDITION_MEAN):
        configs_averaging = [
            ExperimentConfigAveraging(
                extraction_layer=extraction_layer,
                beta=beta,
            )
            for extraction_layer in list_extraction_layers
            for beta in list_beta_averaging
        ]

        averaged_activations_cache = cache_activation_vectors(
            activations_cache=activations_cache,
            list_extraction_layers=list_extraction_layers,
            num_experiments=NUM_EXPERIMENTS,
        )

        batch_size = 150 if experiment_type == ExperimentType.ADDITION else 50
        mta_arg = None if experiment_type == ExperimentType.ADDITION else mean_train_activations
        results_averaging = run_all_actadd_experiments(
            model=model,
            experiment_data=experiment_data,
            averaged_activations_cache=averaged_activations_cache,
            configs_averaging=configs_averaging,
            save_results=SAVE_RESULTS,
            num_experiments=NUM_EXPERIMENTS,
            results_path=RESULTS_PATH,
            task=TASK,
            batch_size=BATCH_SIZE,
            mean_train_activations=mta_arg,
        )

    elif experiment_type == ExperimentType.ADDITION_SEQUENTIAL:
        from utils.steering import generate_sequential_activations
        from utils.actadd import cache_activation_vectors

        START_LAYER = min(list_extraction_layers)
        END_LAYER = max(list_extraction_layers)
        SEQUENTIAL_BETA = list_beta_averaging[0] if list_beta_averaging else 1.0

        print(f"*] Running sequential FV extraction from layer {START_LAYER} to {END_LAYER}")

        sequential_activations_cache, steering_vectors = generate_sequential_activations(
            model=model,
            experiment_data=experiment_data,
            start_layer=START_LAYER,
            end_layer=END_LAYER,
            num_experiments=NUM_EXPERIMENTS,
            device=DEVICE,
            beta=SEQUENTIAL_BETA,
        )

        configs_averaging = [
            ExperimentConfigAveraging(
                extraction_layer=layer,
                beta=beta,
            )
            for layer in list_extraction_layers
            for beta in list_beta_averaging
        ]

        averaged_activations_cache = cache_activation_vectors(
            activations_cache=sequential_activations_cache,
            list_extraction_layers=list_extraction_layers,
            num_experiments=NUM_EXPERIMENTS,
        )

        results_averaging = run_all_actadd_experiments(
            model=model,
            experiment_data=experiment_data,
            averaged_activations_cache=averaged_activations_cache,
            configs_averaging=configs_averaging,
            save_results=SAVE_RESULTS,
            num_experiments=NUM_EXPERIMENTS,
            results_path=RESULTS_PATH,
            task=TASK,
            batch_size=50,
            mean_train_activations=None,
        )

    else:
        raise ValueError(f"Invalid experiment type: {experiment_type}")
