import torch
import math
from typing import List
from tqdm import tqdm


def extract_activations_last_token(model, steering_prompts, extraction_layers, device):
    """
    Extract activations for the last token of each steering prompt from specific layers of the model.

    Parameters:
    - model (HookedTransformer): The model used for generating text.
    - steering_prompts (list): List of steering prompts to extract activations for.
    - extraction_layers (list): The layers from which activations are extracted.
    - device (str): The computing device (e.g., 'cuda', 'cpu').

    Returns:
    - dict: A dictionary where each key is a layer number and each value is the
            activations for the last token of each prompt. Shape: (n_prompts, n_activations).
    """
    activations_dict = {}
    names = [f"blocks.{layer}.hook_resid_pre" for layer in extraction_layers]
    cache, caching_hooks, _ = model.get_caching_hooks(lambda n: n in names)

    with model.hooks(fwd_hooks=caching_hooks):
        model.tokenizer.padding_side = "left"
        _ = model(steering_prompts)

    for layer in extraction_layers:
        prompt_activations = cache[f"blocks.{layer}.hook_resid_pre"].detach().cpu()
        last_token_activations = prompt_activations[:, -1, :].squeeze()
        activations_tensor = torch.tensor(
            last_token_activations.numpy(), dtype=torch.float, device='cpu'
        )
        activations_dict[layer] = activations_tensor

    return activations_dict


def extract_activations_multi_token(model, steering_prompts, extraction_layers, device, num_tokens=5):
    """
    Extract activations for the last N tokens of each steering prompt from specific layers of the model.

    Parameters:
    - model (HookedTransformer): The model used for generating text.
    - steering_prompts (list): List of steering prompts to extract activations for.
    - extraction_layers (list): The layers from which activations are extracted.
    - device (str): The computing device (e.g., 'cuda', 'cpu').
    - num_tokens (int): Number of last tokens to extract activations for.

    Returns:
    - dict: A dictionary where each key is a layer number and each value is a list of
            activations for each token position. Each element has shape: (n_prompts, n_activations).
    """
    activations_dict = {}
    names = [f"blocks.{layer}.hook_resid_pre" for layer in extraction_layers]
    cache, caching_hooks, _ = model.get_caching_hooks(lambda n: n in names)

    with model.hooks(fwd_hooks=caching_hooks):
        model.tokenizer.padding_side = "left"
        _ = model(steering_prompts)

    for layer in extraction_layers:
        prompt_activations = cache[f"blocks.{layer}.hook_resid_pre"].detach().cpu()
        # Extract the last num_tokens activations
        # Handle case where sequence might be shorter than num_tokens
        actual_num_tokens = min(num_tokens, prompt_activations.shape[1])
        
        # Store activations for each token position separately
        # Token position: seq_len - num_tokens + token_idx
        token_activations = []
        for token_idx in range(actual_num_tokens):
            # Get activations for this specific token position (from the end)
            token_act = prompt_activations[:, -(actual_num_tokens - token_idx), :]
            token_activations.append(token_act)
        
        # Pad if necessary (though unlikely with our setup)
        if actual_num_tokens < num_tokens:
            padding = torch.zeros(prompt_activations.shape[0], prompt_activations.shape[2])
            for _ in range(num_tokens - actual_num_tokens):
                token_activations.insert(0, padding)
        
        activations_dict[layer] = token_activations

    return activations_dict


def generate_sequential_activations(
    model,
    experiment_data: dict,
    start_layer: int,
    end_layer: int,
    num_experiments: int,
    device: str = "cuda",
    beta: float = 1.0,
):
    """
    Sequentially extract steering vectors from layer n to m.
    
    For each layer i from start_layer to end_layer:
    1. Extract steering vector from layer i (after applying previous layers' steering)
    2. Compute the steering vector
    3. Add it to layer i
    4. Continue to layer i+1
    
    Parameters:
    - model: HookedTransformer model
    - experiment_data: Dictionary containing steering examples
    - start_layer: Starting layer (n)
    - end_layer: Ending layer (m)
    - num_experiments: Number of experiments
    - device: Computing device
    - beta: Scaling factor for steering
    
    Returns:
    - sequential_activations_cache: Dict with sequential activations for each layer
    - steering_vectors: Dict with computed steering vectors for each layer
    """
    from baukit import TraceDict
    
    sequential_activations_cache = {exp: {} for exp in range(num_experiments)}
    steering_vectors = {exp: {} for exp in range(num_experiments)}
    
    list_extraction_layers = list(range(start_layer, end_layer + 1))
    
    with tqdm(total=num_experiments * len(list_extraction_layers), desc="Sequential activation extraction") as pbar:
        for exp in range(num_experiments):
            steering_examples = experiment_data[exp]["steering_examples"]
            
            accumulated_steering = None
            
            for layer_idx, layer in enumerate(list_extraction_layers):
                hook_name = f"blocks.{layer}.hook_resid_pre"
                
                names = [hook_name]
                cache, caching_hooks, _ = model.get_caching_hooks(lambda n: n in names)
                
                def create_intervention_hook(steering_vec, beta_val):
                    def hook(resid_pre, hook_name):
                        if accumulated_steering is not None:
                            resid_pre[:, -1, :] += accumulated_steering * beta_val
                        return resid_pre
                    return hook
                
                intervention_hook = create_intervention_hook(accumulated_steering, beta) if accumulated_steering is not None else None
                
                with model.hooks(fwd_hooks=caching_hooks):
                    model.tokenizer.padding_side = "left"
                    _ = model(steering_examples)
                
                prompt_activations = cache[hook_name].detach().cpu()
                last_token_activations = prompt_activations[:, -1, :]
                
                steering_vector = torch.mean(last_token_activations, dim=0)
                steering_vectors[exp][layer] = steering_vector.cpu()
                
                sequential_activations_cache[exp][layer] = last_token_activations.cpu()
                
                if accumulated_steering is None:
                    accumulated_steering = steering_vector
                else:
                    accumulated_steering = accumulated_steering + steering_vector
                
                pbar.update(1)
    
    return sequential_activations_cache, steering_vectors


def generate_activations(
    model,
    experiment_data: dict,
    list_extraction_layers: List[int],
    num_experiments: int,
    device: str = "cuda",
    num_tokens: int = 5,
    batch_size: int = 50,
):
    """
    Generate activations cache for steering examples with batch processing to save memory.
    
    Args:
        model: The model
        experiment_data: Dictionary containing steering_examples
        list_extraction_layers: Layers to extract from
        num_experiments: Number of experiments
        device: Computing device
        num_tokens: Number of last tokens to extract
        batch_size: Number of steering examples to process at once (lower = less memory)
    """
    import gc
    
    activations_cache = {exp: {} for exp in range(num_experiments)}
    
    for exp in range(num_experiments):
        steering_examples = experiment_data[exp]["steering_examples"]
        total_examples = len(steering_examples)
        num_batches = math.ceil(total_examples / batch_size)
        
        print(f"  Experiment {exp}: Processing {total_examples} examples in {num_batches} batches")
        
        for layer in list_extraction_layers:
            activations_cache[exp][layer] = [None] * num_tokens
        
        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_examples)
            batch_examples = steering_examples[batch_start:batch_end]
            
            print(f"    Batch {batch_idx + 1}/{num_batches}: examples {batch_start}-{batch_end}")
            
            activations_dict = extract_activations_multi_token(
                model,
                batch_examples,
                list_extraction_layers,
                device=device,
                num_tokens=num_tokens,
            )
            
            for layer in list_extraction_layers:
                for token_idx in range(len(activations_dict[layer])):
                    if activations_cache[exp][layer][token_idx] is None:
                        activations_cache[exp][layer][token_idx] = activations_dict[layer][token_idx].cpu()
                    else:
                        activations_cache[exp][layer][token_idx] = torch.cat(
                            [activations_cache[exp][layer][token_idx], activations_dict[layer][token_idx].cpu()],
                            dim=0
                        )
            
            del activations_dict
            gc.collect()
            torch.cuda.empty_cache()
    
    return activations_cache


def steer(C, x, beta):
    """
    Steers the given vector x using the conceptor C via residual addition.

    Instead of overwriting x, we inject only the "missing" direction that the
    conceptor believes x should have but currently lacks:

        delta = C @ x - x        # component C projects onto, minus original
        x_new = x + beta * delta # gently supplement rather than forcibly replace

    When beta=0 the activation is unchanged; when beta=1 it is fully projected
    onto the conceptor subspace (x_new = C @ x); intermediate values blend the
    original signal with the conceptor's preferred direction.

    Args:
        C (torch.Tensor): The conceptor matrix.
        x (torch.Tensor): The vector to be steered.
        beta (float): Interpolation strength.
                      0 → no change, 1 → full projection onto C's subspace.

    Returns:
        torch.Tensor: The steered vector.
    """
    C = C.to(x.dtype)
    delta = torch.matmul(C, x) - x   # "missing" direction
    return x + beta * delta


def top_1_first_tokens(model, prompts: List[str], fwd_hooks=[], soft_prompt_manager=None, learned_tv=None):
    """
    Retrieves the top token predictions for the first tokens after the prompts.

    Parameters:
    - model: Language model with hooks and tokenizer.
    - prompts (List[str]): List of prompt strings.
    - fwd_hooks (list, optional): List of forward hooks to apply during the model run.
    - soft_prompt_manager (SoftPromptManager, optional): If provided, a ``hook_embed``
      hook is automatically prepended to ``fwd_hooks`` so that the trained soft-prompt
      embeddings replace think/colon tokens before any other hooks fire.
    - learned_tv (LearnedTV, optional): If provided, num_positions dummy tokens are
      appended to the right of each sequence, their embeddings are replaced with
      learned vectors via hook_embed, and the prediction is taken from the last
      dummy token's logits instead of the original last token.

    Returns:
    - List[str]: List of top predicted tokens.
    """
    top_tokens = []

    model.tokenizer.padding_side = "left"
    input_prompts_tokenized = model.to_tokens(prompts)

    # Append dummy tokens only when num_positions > 0
    if learned_tv is not None and learned_tv.num_positions > 0:
        input_prompts_tokenized = learned_tv.append_dummy_ids(input_prompts_tokenized)

    all_hooks = list(fwd_hooks)

    # LTV embed hook: replace last P embeddings (only when num_positions > 0)
    if learned_tv is not None and learned_tv.num_positions > 0:
        ltv_embed_hook = learned_tv.make_embed_hook()
        if ltv_embed_hook is not None:
            all_hooks = [("hook_embed", ltv_embed_hook)] + all_hooks

    if soft_prompt_manager is not None:
        embed_hook = soft_prompt_manager.make_embed_hook(input_prompts_tokenized)
        all_hooks  = [("hook_embed", embed_hook)] + all_hooks

    with model.hooks(fwd_hooks=all_hooks):
        logits, _ = model.run_with_cache(input_prompts_tokenized, remove_batch_dim=True)
        next_logits = logits[:, -1, :]   # last token = last dummy token when learned_tv is set
        next_probabilities = next_logits.softmax(dim=-1)
        top_indices = torch.argmax(next_probabilities, dim=-1)

        for index in top_indices:
            decoded_token = model.tokenizer.decode([index.item()])
            top_tokens.append(decoded_token)

    return top_tokens


def generate_bootstrapped_conceptors_cache(
    model,
    experiment_data: dict,
    list_extraction_layers: List[int],
    num_experiments: int,
    list_apertures: List[float],
    beta: float,
    device: str = "cuda",
    num_tokens: int = 5,
    batch_size: int = 50,
    mean_train_activations=None,
):
    """
    Bootstrap conceptor extraction: each token's conceptor is learned from
    activations collected while all *previously* learned conceptors are active.

    Motivation
    ----------
    The standard approach extracts all token-position activations from a single
    clean forward pass, so C_0 … C_{N-1} are each calibrated to *clean*
    activations.  At inference time all N conceptors fire simultaneously, but
    none of them has seen what the model looks like when the earlier conceptors
    are already steering — they are mutually inconsistent.

    This function fixes that by building the conceptors one at a time in a
    causal chain:

        Step 0 : clean forward pass → extract pos 0 activations → learn C_0
        Step 1 : steer pos 0 with C_0 → extract pos 1 activations → learn C_1
        Step 2 : steer pos 0,1 with C_0,C_1 → extract pos 2 activations → learn C_2
        …
        Step k : steer pos 0..k-1 with C_0..C_{k-1} → extract pos k → learn C_k

    Each C_k therefore models "what the model should look like at position k
    *given that the previous positions have already been steered*", making all
    N conceptors collectively self-consistent.

    Parameters
    ----------
    model : HookedTransformer
    experiment_data : dict
        Must contain ``experiment_data[exp]["steering_examples"]``.
    list_extraction_layers : list[int]
        Layers at which conceptors are extracted and later applied.
    num_experiments : int
    list_apertures : list[float]
        Apertures to compute.  A median pivot aperture is computed first;
        all others are obtained by rescaling.
    beta : float
        The steering strength used *during extraction* (should match the beta
        you plan to use at inference time for best calibration).
    device : str
    num_tokens : int
        Number of trailing token positions (= number of think tokens).
    batch_size : int
        Examples per forward pass.
    mean_train_activations : optional dict
        If provided, activations are mean-centred before computing conceptors.

    Returns
    -------
    conceptors_cache : dict
        Same format as ``cache_conceptors``:
        ``conceptors_cache[exp][(layer, aperture)][token_idx]`` → Tensor (d, d)
        on *device*.
    """
    from utils.conceptors import compute_conceptor, rescale_conceptor
    import gc

    pivot_aperture = sorted(list_apertures)[len(list_apertures) // 2]

    # conceptors built so far: [exp][layer] → list of k tensors (on CPU)
    built = {
        exp: {layer: [] for layer in list_extraction_layers}
        for exp in range(num_experiments)
    }

    hook_names = [f"blocks.{layer}.hook_resid_pre" for layer in list_extraction_layers]

    for token_step in tqdm(range(num_tokens), desc="Bootstrapped conceptor extraction"):
        for exp in range(num_experiments):
            steering_examples = experiment_data[exp]["steering_examples"]
            total_examples    = len(steering_examples)
            num_batches       = math.ceil(total_examples / batch_size)

            # Accumulate activations at position token_step across batches
            step_acts = {layer: [] for layer in list_extraction_layers}

            for batch_idx in range(num_batches):
                b_start   = batch_idx * batch_size
                b_end     = min(b_start + batch_size, total_examples)
                batch_ex  = steering_examples[b_start:b_end]

                # ── caching hooks (read resid_pre at all extraction layers) ──
                cache, caching_hooks, _ = model.get_caching_hooks(
                    lambda n: n in hook_names
                )

                # ── steering hooks for positions 0 .. token_step-1 ──
                steer_hooks = []
                if token_step > 0:
                    for layer in list_extraction_layers:
                        prior_conceptors = built[exp][layer]   # list of token_step tensors
                        k = len(prior_conceptors)              # == token_step

                        def _make_steer_hook(conceptors_list, n_total, k_steer):
                            def _hook(resid_pre, hook):
                                batch_sz, seq_len, _ = resid_pre.shape
                                for idx in range(k_steer):
                                    pos = seq_len - n_total + idx
                                    if not (0 <= pos < seq_len):
                                        continue
                                    C = conceptors_list[idx].to(resid_pre.device).to(resid_pre.dtype)
                                    for i in range(batch_sz):
                                        x = resid_pre[i, pos, :]
                                        delta = torch.matmul(C, x) - x
                                        resid_pre[i, pos, :] = x + beta * delta
                            return _hook

                        steer_hooks.append((
                            f"blocks.{layer}.hook_resid_pre",
                            _make_steer_hook(prior_conceptors, num_tokens, k),
                        ))

                # Steer hooks run *before* cache hooks (registered first)
                with model.hooks(fwd_hooks=steer_hooks + caching_hooks):
                    model.tokenizer.padding_side = "left"
                    _ = model(batch_ex)

                # Slice out only the target token position
                for layer in list_extraction_layers:
                    full_act = cache[f"blocks.{layer}.hook_resid_pre"].detach().cpu()
                    seq_len  = full_act.shape[1]
                    pos      = seq_len - num_tokens + token_step
                    pos      = max(0, min(pos, seq_len - 1))
                    step_acts[layer].append(full_act[:, pos, :])   # (batch, d)

                del cache
                gc.collect()
                torch.cuda.empty_cache()

            # Compute C_{token_step} for each layer
            for layer in list_extraction_layers:
                all_act = torch.cat(step_acts[layer], dim=0)   # (n_examples, d)

                if mean_train_activations is not None:
                    import numpy as np
                    mean_act = mean_train_activations[layer]
                    if isinstance(mean_act, np.ndarray):
                        mean_act = torch.from_numpy(mean_act)
                    all_act = all_act - mean_act.to(all_act.device)

                C = compute_conceptor(all_act.to(device), pivot_aperture)
                built[exp][layer].append(C.cpu())   # store on CPU

    # ── Assemble final cache in standard format ──────────────────────────
    conceptors_cache = {exp: {} for exp in range(num_experiments)}

    for exp in range(num_experiments):
        for layer in list_extraction_layers:
            token_conceptors_pivot = [c.to(device) for c in built[exp][layer]]
            conceptors_cache[exp][(layer, pivot_aperture)] = token_conceptors_pivot

            for aperture in list_apertures:
                if aperture == pivot_aperture:
                    continue
                conceptors_cache[exp][(layer, aperture)] = [
                    rescale_conceptor(c, pivot_aperture, aperture)
                    for c in token_conceptors_pivot
                ]

    return conceptors_cache


def generate_layer_propagation_hooks(token_conceptors, beta, num_tokens, extraction_layer, end_layer):
    """
    Generate hooks for layer-propagation conceptor intervention.

    At layer ``extraction_layer`` the conceptor is applied normally:
        delta  = beta * (C_L @ x_L  -  x_L)
        x'_L   = x_L + delta

    At every subsequent layer k in (extraction_layer, end_layer]:
        x'_k   = x_k + delta          # same delta is propagated forward
        (delta is unchanged, so delta_{k} == delta_{k-1} == … == delta_L)

    The "snowball" effect comes from the fact that each transformer layer
    processes the modified residual stream, and we additionally keep injecting
    the original delta, so the total shift grows with depth.

    Parameters
    ----------
    token_conceptors : list[torch.Tensor]
        One conceptor matrix per token position (len == num_tokens).
    beta : float
        Scaling factor for the initial conceptor intervention.
    num_tokens : int
        Number of trailing token positions to steer.
    extraction_layer : int
        Layer where the conceptor is extracted and first applied.
    end_layer : int
        Last layer that receives the propagated delta.

    Returns
    -------
    hooks : list[tuple[str, callable]]
        Ready-to-use (hook_name, hook_fn) pairs for ``model.hooks()``.
    state : dict
        Shared mutable state; ``state["delta"]`` holds the current delta
        tensor and can be inspected after a forward pass for debugging.
    """
    state = {"delta": None}

    # ------------------------------------------------------------------ #
    #  Hook for the extraction layer  (computes & applies initial delta)  #
    # ------------------------------------------------------------------ #
    def extraction_hook(resid_pre, hook):
        batch_size, seq_len, _ = resid_pre.shape
        delta = torch.zeros_like(resid_pre)

        for i in range(batch_size):
            for token_idx in range(num_tokens):
                token_pos = seq_len - num_tokens + token_idx
                if not (0 <= token_pos < seq_len):
                    continue
                conceptor = token_conceptors[token_idx].to(resid_pre.device)
                x = resid_pre[i, token_pos, :]
                # delta = beta * (C @ x - x)  [residual: missing direction]
                cx = torch.matmul(conceptor.to(x.dtype), x)
                d = beta * (cx - x)
                resid_pre[i, token_pos, :] = x + d
                delta[i, token_pos, :] = d

        state["delta"] = delta  # store for propagation layers

    # ------------------------------------------------------------------ #
    #  Hook for every propagation layer  (re-injects the same delta)      #
    # ------------------------------------------------------------------ #
    def propagation_hook(resid_pre, hook):
        if state["delta"] is not None:
            resid_pre.add_(state["delta"].to(resid_pre.device))
            # delta_{k+1} = x'_{k+1} - x_{k+1} = delta_k  → state unchanged

    hooks = [(f"blocks.{extraction_layer}.hook_resid_pre", extraction_hook)]
    for layer in range(extraction_layer + 1, end_layer + 1):
        hooks.append((f"blocks.{layer}.hook_resid_pre", propagation_hook))

    return hooks, state


def generate_conceptor_hook(conceptor, beta):
    """
    Generates a hook function to apply a conceptor to the last token.

    Parameters:
    - conceptor (torch.Tensor): Conceptor matrix.
    - beta (float): Scaling factor.

    Returns:
    - function: Hook function for applying conceptor.
    """

    def last_token_steering_hook(resid_pre, hook):
        for i in range(resid_pre.shape[0]):
            current_token_index = resid_pre.shape[1] - 1
            resid_pre[i, current_token_index, :] = steer(
                C=conceptor, x=resid_pre[i, current_token_index, :], beta=beta
            )

    return last_token_steering_hook


def generate_multi_token_conceptor_hook(token_conceptors, beta, num_tokens=5):
    """
    Generates a hook function to apply different conceptors to different token positions.
    
    Parameters:
    - token_conceptors (list): List of conceptor matrices, one for each token.
    - beta (float): Scaling factor.
    - num_tokens (int): Number of tokens to steer (last N tokens).
    
    Returns:
    - function: Hook function for applying conceptors to different token positions.
    """
    
    def multi_token_steering_hook(resid_pre, hook):
        batch_size, seq_len, hidden_dim = resid_pre.shape
        
        for i in range(batch_size):
            # Apply conceptors to the last num_tokens positions
            for token_idx in range(num_tokens):
                # Token position: seq_len - num_tokens + token_idx
                # This gives positions: seq_len-N, seq_len-N+1, ..., seq_len-1
                token_pos = seq_len - num_tokens + token_idx
                
                if token_pos >= 0 and token_pos < seq_len:
                    conceptor = token_conceptors[token_idx]
                    resid_pre[i, token_pos, :] = steer(
                        C=conceptor, x=resid_pre[i, token_pos, :], beta=beta
                    )
    
    return multi_token_steering_hook


def generate_multi_token_addition_hook(token_steering_vectors, beta, num_tokens=5):
    """
    Generates a hook that adds a per-position steering vector to the last
    num_tokens residual-stream positions.
    """
    def multi_token_addition_hook(resid_pre, hook):
        batch_size, seq_len, _ = resid_pre.shape
        for i in range(batch_size):
            for token_idx in range(num_tokens):
                token_pos = seq_len - num_tokens + token_idx
                if not (0 <= token_pos < seq_len):
                    continue
                sv = token_steering_vectors[token_idx].to(resid_pre.device).to(resid_pre.dtype)
                resid_pre[i, token_pos, :] = resid_pre[i, token_pos, :] + beta * sv
    return multi_token_addition_hook


def generate_conceptor_hook_mean_centered(conceptor, mean_train, beta):
    """
    Generates a hook function to apply a mean-centered conceptor to the last token.

    Parameters:
    - conceptor (torch.Tensor): Conceptor matrix.
    - mean_train (torch.Tensor): Mean training vector.
    - beta (float): Scaling factor.

    Returns:
    - function: Hook function for applying mean-centered conceptor.
    """

    def last_token_steering_hook(resid_pre, hook):
        for i in range(resid_pre.shape[0]):
            current_token_index = resid_pre.shape[1] - 1
            resid_pre[i, current_token_index, :] = (
                steer(
                    C=conceptor,
                    x=resid_pre[i, current_token_index, :] - mean_train,
                    beta=beta,
                )
                + mean_train
            )

    return last_token_steering_hook


def generate_ave_hook_addition(steering_vector, beta):
    """
    Generates a hook function to add a steering vector to the last token.

    Parameters:
    - steering_vector (torch.Tensor): Steering vector.
    - beta (float): Scaling factor.

    Returns:
    - function: Hook function for adding steering vector.
    """

    def last_token_steering_hook(resid_pre, hook):
        for i in range(resid_pre.shape[0]):
            current_token_index = resid_pre.shape[1] - 1
            resid_pre[i, current_token_index, :] += steering_vector.squeeze().to(resid_pre.device) * beta

    return last_token_steering_hook


def generate_ave_hook_addition_mean_centered(steering_vector, mean_train, beta):
    """
    Generates a hook function to add a mean-centered steering vector to the last token.

    Parameters:
    - steering_vector (torch.Tensor): Steering vector.
    - mean_train (torch.Tensor): Mean training vector.
    - beta (float): Scaling factor.

    Returns:
    - function: Hook function for adding mean-centered steering vector.
    """

    def last_token_steering_hook(resid_pre, hook):
        for i in range(resid_pre.shape[0]):
            current_token_index = resid_pre.shape[1] - 1
            resid_pre[i, current_token_index, :] += (
                steering_vector.squeeze().to(resid_pre.device) - mean_train.to(resid_pre.device)
            ) * beta

    return last_token_steering_hook