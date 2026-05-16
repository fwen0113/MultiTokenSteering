import numpy as np
import torch
from tqdm import tqdm
from typing import Dict, List, Optional

'''
def scale_conceptor(C, aperture_scaling_factor):
    d = C.shape[0]
    M = C + (aperture_scaling_factor**-2) * (torch.eye(d, device=C.device) - C)
    M = M + 1e-7 * torch.eye(d, dtype=M.dtype, device=M.device)
    return C @ torch.linalg.pinv(M)
'''
'''
def scale_conceptor(C, aperture_scaling_factor):
    d = C.shape[0]
    eye = torch.eye(d, dtype=C.dtype, device=C.device)
    M = C + (aperture_scaling_factor ** -2) * (eye - C)
    # 对称化 + ridge，防止 pinv 内部 SVD 崩溃
    M = 0.5 * (M + M.T)
    M = M + 1e-4 * eye
    return C @ torch.linalg.pinv(M, rcond=1e-4)
'''
def scale_conceptor(C, aperture_scaling_factor):
    return C @ torch.inverse(C + (aperture_scaling_factor**-2) * (torch.eye(C.shape[0], device=C.device) - C))

def rescale_conceptor(C, prev_alpha, new_alpha):
    if prev_alpha == new_alpha:
        return C
    return scale_conceptor(C, new_alpha / prev_alpha)

def rescale_conceptor(C, prev_alpha, new_alpha):
    return scale_conceptor(C, new_alpha / prev_alpha)


def compute_conceptor(X, aperture, ridge: float = 1e-4):
    """
    Compute conceptor matrix  C = R (R + alpha^{-2} I)^{-1},  where R = X^T X / n.

    Robust against every failure mode that arises in practice:

    1. fp16 input  → cast to fp32 (SVD/eigh unsupported / unstable on fp16)
    2. NaN / Inf rows  → filtered out before forming R
       (common when beta is large or soft-prompt activations overflow fp16)
    3. Too few valid samples  → return zero matrix (= no steering at this position)
    4. Near-singular R (n_samples << d_model, repeated singular values)
       → auto-escalating ridge: 1e-4 → 1e-3 → 1e-2 → 1e-1 → 1.0
    5. Numerical asymmetry in R  → explicit symmetrisation before eigh
    6. eigh still fails after all ridge levels  → fallback linalg.svd on
       strongly regularised R (much more stable than the deprecated svd API)

    Parameters
    ----------
    X : torch.Tensor  shape (n_samples, d_model)
    aperture : float
    ridge : float   initial ridge value (default 1e-4)

    Returns
    -------
    torch.Tensor  shape (d_model, d_model), dtype float32, on same device as X
    """
    # ── 1. cast to fp32 ──────────────────────────────────────────────────────
    X = X.to(torch.float32)

    # ── 2. filter NaN / Inf rows ─────────────────────────────────────────────
    finite_mask = torch.isfinite(X).all(dim=1)
    X = X[finite_mask]
    n, d = X.shape
    print(f"  [compute_conceptor] n={n}, d={d}, aperture={aperture}")  # ← 加这行
    
    bad = int((~finite_mask).sum().item())
    if bad > 0:
        import warnings
        warnings.warn(
            f"compute_conceptor: dropping {bad}/{X.shape[0]} rows with NaN/Inf "
            f"(likely caused by large beta or fp16 overflow during bootstrapped "
            f"or soft-prompt extraction)."
        )
        X = X[finite_mask]

    n, d = X.shape

    # ── 3. too few samples → zero conceptor (no steering) ───────────────────
    if n < 2:
        return torch.zeros(d, d, device=X.device, dtype=torch.float32)

    # ── 4. form correlation matrix ───────────────────────────────────────────
    R = (X.T @ X) / n                                    # (d, d)

    # ── 5. symmetrise to guard against tiny fp32 rounding asymmetries ────────
    R = 0.5 * (R + R.T)

    # ── 6. eigh with auto-escalating ridge ───────────────────────────────────
    eye    = torch.eye(d, dtype=torch.float32, device=X.device)
    evals  = None
    U      = None
    ridge_levels = (ridge, 1e-3, 1e-2, 1e-1, 1.0)

    for r in ridge_levels:
        try:
            evals, U = torch.linalg.eigh(R + r * eye)
            break
        except (torch._C._LinAlgError, RuntimeError):
            continue

    # ── 7. fallback: linalg.svd on strongly regularised R ────────────────────
    if evals is None:
        try:
            Rr    = R + 1.0 * eye
            U_sv, S_sv, _ = torch.linalg.svd(Rr)
            # linalg.svd returns singular values descending → match eigh ascending convention
            evals = S_sv.flip(0)
            U     = U_sv.flip(1)
        except (torch._C._LinAlgError, RuntimeError):
            # absolute last resort
            return torch.zeros(d, d, device=X.device, dtype=torch.float32)

    # ── 8. compute conceptor from eigen-decomposition ────────────────────────
    # eigh returns eigenvalues ascending; flip to descending for clarity
    evals  = evals.clamp_min(1e-10)
    S_sq   = evals.flip(0)      # descending
    U      = U.flip(1)          # matching eigenvectors

    alpha_sq = float(aperture) ** (-2)
    weights  = S_sq / (S_sq + alpha_sq)               # (d,)
    C        = (U * weights) @ U.T                    # (d, d)
    return C


def compute_conceptor(X, aperture):
    """
    Computes the conceptor matrix for a given input matrix X.
    (PyTorch version)

    Parameters:
    - X (torch.Tensor): Input matrix of shape (n_samples, n_features).
    - torch.Tensor: Conceptor matrix of shape (n_features, n_features).
    """
    R = torch.matmul(X.T, X) / X.shape[0]
    U, S, _ = torch.svd(R)
    C = U * (S / (S + (aperture ** (-2)) * torch.ones(S.shape, device=X.device))) @ U.T
    return C


def compute_conceptor(X, aperture, ridge: float = 1e-4):
    """
    Computes the conceptor matrix for a given input matrix X.
    (PyTorch version)

    Parameters:
    - X (torch.Tensor): Input matrix of shape (n_samples, n_features).
    - torch.Tensor: Conceptor matrix of shape (n_features, n_features).
    """

    X = X.to(torch.float32)
    
    # 过滤 NaN/Inf
    finite_mask = torch.isfinite(X).all(dim=1)
    X = X[finite_mask]
    n, d = X.shape
    if n < 2:
        return torch.zeros(d, d, device=X.device, dtype=torch.float32)
    
    R = (X.T @ X) / n
    R = 0.5 * (R + R.T)                         # 对称化
    R = R.to(torch.float32)  
    R = torch.matmul(X.T, X) / X.shape[0]
    U, S, _ = torch.svd(R)
    C = U * (S / (S + (aperture ** (-2)) * torch.ones(S.shape, device=X.device))) @ U.T
    return C


def combine_conceptors_and(C1, C2):
    I   = torch.eye(C1.shape[0], device=C1.device)
    eps = 1e-7
    C1_inv = torch.inverse(C1 + eps * torch.eye(C1.shape[0], dtype=C1.dtype, device=C1.device))
    C2_inv = torch.inverse(C2 + eps * torch.eye(C2.shape[0], dtype=C2.dtype, device=C2.device))
    combined_inv = C1_inv + C2_inv - I
    combined = torch.inverse(
        combined_inv + eps * torch.eye(C1.shape[0], dtype=combined_inv.dtype, device=combined_inv.device)
    )
    return combined


def combine_conceptors(C1, C2):
    I   = torch.eye(C1.shape[0], device=C1.device)
    eps = 1e-7
    I_C1_inv = torch.inverse(I - C1 + eps * torch.eye(C1.shape[0], dtype=I.dtype, device=C1.device))
    I_C2_inv = torch.inverse(I - C2 + eps * torch.eye(C2.shape[0], dtype=I.dtype, device=C2.device))
    combined_inv = I_C1_inv + I_C2_inv - I
    combined = torch.inverse(
        combined_inv + eps * torch.eye(C1.shape[0], dtype=combined_inv.dtype, device=combined_inv.device)
    )
    return I - combined


def cache_conceptors(
    activations_cache: Dict[int, Dict[int, List[torch.Tensor]]],
    list_extraction_layers: List[int],
    list_apertures: List[float],
    num_experiments: int,
    mean_train_activations: Optional[Dict[int, torch.Tensor]] = None,
    use_conceptor_rescaling: bool = True,
    use_sequential: bool = False,
    device: str = "cuda",
    num_thought_tokens: int = 5,
):
    """
    Pre-compute conceptor matrices for every (experiment, layer, aperture, token_position)
    combination.

    activations_cache[exp][layer]  →  list of length num_thought_tokens
        activations_cache[exp][layer][token_idx]  →  Tensor (n_samples, d_model)

    Returns
    -------
    conceptors_cache[exp][(layer, aperture)]  →  list of length num_thought_tokens
        conceptors_cache[exp][(layer, aperture)][token_idx]  →  Tensor (d_model, d_model)

    Sequential mode (use_sequential=True)
    --------------------------------------
    Instead of computing each position's Conceptor independently, we model the
    causal structure between positions:

        Position 0:  C_0 = conceptor(X_0)

        Position i:  X_i_cond = X_i @ (I - C_{i-1})   # remove already-captured subspace
                     C_i_delta = conceptor(X_i_cond)    # new information at position i
                     C_i = C_{i-1} OR C_i_delta         # OR-accumulate over 0..i

    So token_conceptors[i] spans the union of all relevant subspaces from position 0
    through position i, respecting the causal ordering of the soft-prompt tokens.
    """
    conceptors_cache = {exp: {} for exp in range(num_experiments)}

    num_tokens         = num_thought_tokens
    total_computations = len(list_extraction_layers) * num_experiments * num_tokens
    if not use_conceptor_rescaling:
        total_computations *= len(list_apertures)

    def _center(activations, layer):
        """Subtract layer mean if provided."""
        if mean_train_activations is not None:
            mean_act = mean_train_activations[layer]
            if isinstance(mean_act, np.ndarray):
                mean_act = torch.from_numpy(mean_act).to(device)
            activations = activations - mean_act.to(activations.device)
        return activations

    def _compute_sequential(token_activations_list, aperture):
        """
        Compute OR-accumulated sequential conceptors for one (layer, aperture).

        Returns a list of length num_tokens where element i is:
            C_0 OR C_1 OR ... OR C_i
        """
        token_conceptors = []
        C_accum = None
        for activations in token_activations_list:
            X = activations.to(device).to(torch.float32)

            if C_accum is None:
                # ── position 0: normal conceptor ─────────────────────────────
                C_delta = compute_conceptor(X, aperture)
                C_accum = C_delta
            else:
                # ── position i: condition on accumulated subspace ─────────────
                # Project X onto the orthogonal complement of C_accum:
                # whatever isn't already captured by positions 0..i-1
                I      = torch.eye(C_accum.shape[0], device=device, dtype=C_accum.dtype)
                X_cond = X @ (I - C_accum)

                C_delta = compute_conceptor(X_cond, aperture)

                # OR-combine: C_accum now spans union of subspaces 0..i
                C_accum = combine_conceptors(C_accum, C_delta)

            token_conceptors.append(C_accum)
        return token_conceptors

    with tqdm(total=total_computations, desc="Precomputing conceptors") as pbar:
        for exp in range(num_experiments):
            for layer in list_extraction_layers:
                # Centre activations once, reuse across apertures
                token_activations_list = [
                    _center(acts, layer)
                    for acts in activations_cache[exp][layer]
                ]

                if use_conceptor_rescaling:
                    # ── compute at pivot aperture, rescale for others ─────────
                    pivot_aperture = sorted(list_apertures)[len(list_apertures) // 2]

                    if use_sequential:
                        token_conceptors = _compute_sequential(
                            token_activations_list, pivot_aperture
                        )
                    else:
                        token_conceptors = []
                        for activations in token_activations_list:
                            C = compute_conceptor(activations.to(device), pivot_aperture)
                            token_conceptors.append(C)

                    for _ in token_activations_list:
                        pbar.update(1)

                    conceptors_cache[exp][(layer, pivot_aperture)] = token_conceptors

                    for new_aperture in list_apertures:
                        if new_aperture == pivot_aperture:
                            continue
                        rescaled = [
                            rescale_conceptor(c.to(device), pivot_aperture, new_aperture)
                            for c in token_conceptors
                        ]
                        conceptors_cache[exp][(layer, new_aperture)] = rescaled

                else:
                    for aperture in list_apertures:
                        if use_sequential:
                            token_conceptors = _compute_sequential(
                                token_activations_list, aperture
                            )
                        else:
                            token_conceptors = []
                            for activations in token_activations_list:
                                C = compute_conceptor(activations.to(device), aperture)
                                token_conceptors.append(C)
                                pbar.update(1)

                        if use_sequential:
                            for _ in token_activations_list:
                                pbar.update(1)

                        conceptors_cache[exp][(layer, aperture)] = token_conceptors

    return conceptors_cache
