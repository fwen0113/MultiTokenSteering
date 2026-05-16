import numpy as np
import torch
from tqdm import tqdm
from typing import Dict, List, Optional


def scale_conceptor(C, aperture_scaling_factor):
    return C @ torch.inverse(C + (aperture_scaling_factor**-2) * (torch.eye(C.shape[0], device=C.device) - C))


def rescale_conceptor(C, prev_alpha, new_alpha):
    return scale_conceptor(C, new_alpha / prev_alpha)


def compute_conceptor(X, aperture):
    """
    Computes the conceptor matrix for a given input matrix X.
    (PyTorch version)

    Parameters:
    - X (torch.Tensor): Input matrix of shape (n_samples, n_features).
    - torch.Tensor: Conceptor matrix of shape (n_features, n_features).
    """
    # Convert to float32 for SVD computation (svd not implemented for float16 on CPU)
    X = X.to(torch.float32)
    R = torch.matmul(X.T, X) / X.shape[0]
    U, S, _ = torch.svd(R)
    C = U * (S / (S + (aperture ** (-2)) * torch.ones(S.shape, device=X.device))) @ U.T
    return C


def combine_conceptors_and(C1, C2):
    """
    Combines two conceptors C1 and C2 using the given formula. (AND operation, does not work so well)

    Parameters:
    - C1 (torch.Tensor): First conceptor tensor of shape (n_features, n_features).
    - C2 (torch.Tensor): Second conceptor tensor of shape (n_features, n_features).

    Returns:
    - torch.Tensor: Combined conceptor tensor of shape (n_features, n_features).
    """
    I = torch.eye(C1.shape[0], device=C1.device)  # Identity matrix
    C1_inv = torch.inverse(C1)
    C2_inv = torch.inverse(C2)
    combined_inv = C1_inv + C2_inv - I
    combined = torch.inverse(combined_inv)
    return combined


def combine_conceptors(C1, C2):
    """
    TODO: what is this?
    Combines two conceptors C1 and C2 using the given new formula. (OR operation which works much better than AND)

    Parameters:
    - C1 (torch.Tensor): First conceptor tensor of shape (n_features, n_features).
    - C2 (torch.Tensor): Second conceptor tensor of shape (n_features, n_features).

    Returns:
    - torch.Tensor: Combined conceptor tensor of shape (n_features, n_features).
    """
    I = torch.eye(C1.shape[0], device=C1.device)  # Identity matrix
    I_C1_inv = torch.inverse(I - C1)
    I_C2_inv = torch.inverse(I - C2)
    combined_inv = I_C1_inv + I_C2_inv - I
    combined = torch.inverse(combined_inv)
    result = I - combined
    return result


def cache_conceptors(
    activations_cache: Dict[int, Dict[int, List[torch.Tensor]]],
    list_extraction_layers: List[int],
    list_apertures: List[float],
    num_experiments: int,
    mean_train_activations: Optional[Dict[int, torch.Tensor]] = None,
    use_conceptor_rescaling: bool = True,
    device: str = "cuda",
    num_thought_tokens: int = 5,
):
    # Initialize a dictionary to store conceptors for each experiment
    # conceptors_cache[exp][(layer, aperture)][token_idx] = conceptor for that token
    conceptors_cache = {exp: {} for exp in range(num_experiments)}

    # Total number of computations for the progress bar
    # Now we have num_tokens conceptors per layer
    num_tokens = num_thought_tokens  # Use configurable value instead of hardcoded 5
    total_computations = len(list_extraction_layers) * num_experiments * num_tokens
    if not use_conceptor_rescaling:
        total_computations *= len(list_apertures)

    # Precompute conceptors for all layers, apertures, and tokens with a progress bar
    with tqdm(total=total_computations, desc="Precomputing conceptors") as pbar:
        for exp in range(num_experiments):
            for layer in list_extraction_layers:
                # activations_cache[exp][layer] is now a list of activations for each token
                token_activations_list = activations_cache[exp][layer]
                
                if use_conceptor_rescaling:
                    ### first aperture
                    aperture = sorted(list_apertures)[len(list_apertures) // 2]
                    
                    # Compute conceptor for each token separately
                    token_conceptors = []
                    for token_idx, activations in enumerate(token_activations_list):
                        # activations shape: (n_prompts, n_features)
                        # Apply mean centering if mean_train_activations is provided
                        if mean_train_activations is not None:
                            mean_activation = mean_train_activations[layer]
                            if isinstance(mean_activation, np.ndarray):
                                mean_activation = torch.from_numpy(mean_activation).to(device)
                            activations = activations - mean_activation.to(activations.device)
                        
                        # Compute the steering conceptor using cached activations (keep on GPU)
                        activations_gpu = activations.to(device)
                        conceptor = compute_conceptor(activations_gpu, aperture)
                        token_conceptors.append(conceptor)
                        pbar.update(1)
                    
                    # Store the list of conceptors (one per token) in the cache
                    conceptors_cache[exp][(layer, aperture)] = token_conceptors
                    
                    ### other apertures
                    for new_aperture in list_apertures:
                        if new_aperture != aperture:
                            # Rescale each token's conceptor (keep on GPU)
                            rescaled_conceptors = []
                            for conceptor in token_conceptors:
                                conceptor_gpu = conceptor.to(device)
                                new_conceptor = rescale_conceptor(conceptor_gpu, aperture, new_aperture)
                                rescaled_conceptors.append(new_conceptor)
                                pbar.update(1)
                            conceptors_cache[exp][(layer, new_aperture)] = rescaled_conceptors
                else:
                    for aperture in list_apertures:
                        # Compute conceptor for each token separately (keep on GPU)
                        token_conceptors = []
                        for token_idx, activations in enumerate(token_activations_list):
                            # Apply mean centering if mean_train_activations is provided
                            if mean_train_activations is not None:
                                mean_activation = mean_train_activations[layer]
                                if isinstance(mean_activation, np.ndarray):
                                    mean_activation = torch.from_numpy(mean_activation).to(device)
                                activations = activations - mean_activation.to(activations.device)
                            
                            # Compute the steering conceptor using cached activations (keep on GPU)
                            activations_gpu = activations.to(device)
                            conceptor = compute_conceptor(activations_gpu, aperture)
                            token_conceptors.append(conceptor)
                            pbar.update(1)
                        
                        # Store the list of conceptors (one per token) in the cache
                        conceptors_cache[exp][(layer, aperture)] = token_conceptors

    return conceptors_cache
