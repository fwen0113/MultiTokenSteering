"""
utils/learned_tv.py
===================
Learned Task Vector (LTV) — dummy-token variant.

Architecture
------------
num_positions dummy tokens are appended to the right of the real sequence:

    [pad, ..., real_tokens, d0, d1, ..., d_{P-1}]
                            ↑──────────────────↑
                            P learnable embeddings

Each dummy token attends to the full real sequence via the normal attention
mechanism, so the transformer itself propagates information through them —
every dummy token gets a full pass through all model layers, giving P extra
"reasoning steps" before the final prediction.

Learnable parameters
--------------------
1. dummy_embeddings : nn.Parameter (P, d_model)
   Input embeddings for the dummy tokens.  N(0,0.02) init.
   Always trained.

2. residual_vectors : nn.ParameterList  (range_size × P vectors of d_model)
   Optional: additionally inject a learned residual into the dummy token
   positions at each of the range_size consecutive layers starting at
   start_layer.  Zero init.  Only trained when range_size > 0.

   range_size = 0  →  pure dummy-token LTV (no residual injection).
   range_size > 0  →  dummy tokens + residual nudge at those layers.

Prediction
----------
logits[:, -1, :]  — always the last dummy token's output.

Key CLI parameters
------------------
    --list_extraction_layers    start layers (ignored when range_size=0)
    --ltv_range_size            0 = pure dummy token; >0 = + residual layers
    --ltv_num_positions         P: number of dummy tokens to append
    --ltv_epochs / --ltv_lr / --ltv_batch_size / --ltv_accum_steps
    --ltv_num_steering_prompts  training examples cap
    --ltv_save_path / --ltv_load_path
"""

import math
import random
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from typing import List, Optional


class LearnedTV:
    """
    Appends num_positions learnable dummy tokens to every sequence and trains
    their embeddings (plus optional per-layer residual vectors) via gradient
    descent on CE loss.

    Usage
    -----
    # Pure dummy token (range_size=0)
    ltv = LearnedTV(model, num_positions=4, device=DEVICE)
    ltv.train(experiment_data, num_experiments=1, ...)
    # inference:
    hooks = ltv.make_hooks(beta=1.0)          # [] when range_size=0
    top_1_first_tokens(..., fwd_hooks=hooks, learned_tv=ltv)

    # Dummy token + residual injection at layers 8-13
    ltv = LearnedTV(model, num_positions=4, start_layer=8, range_size=6, device=DEVICE)
    ltv.train(...)
    hooks = ltv.make_hooks(beta=beta)
    top_1_first_tokens(..., fwd_hooks=hooks, learned_tv=ltv)
    """

    def __init__(
        self,
        model,
        num_positions: int,
        device:        str,
        start_layer:   int         = 0,
        range_size:    int         = 0,
        dtype:         torch.dtype = torch.float32,
        vector_type:   str         = "all",
    ):
        """
        vector_type : str
            "all"          — use both dummy embeddings + residual vectors (default)
            "dummy_only"   — only dummy embeddings, no residual injection
            "residual_only"— only residual injection, no dummy embedding substitution
        """
        assert vector_type in ("all", "dummy_only", "residual_only"), (
            f"vector_type must be 'all', 'dummy_only', or 'residual_only', got {vector_type!r}"
        )
        self.model         = model
        self.num_positions = num_positions
        self.start_layer   = start_layer
        self.range_size    = range_size
        self.layers        = list(range(start_layer, start_layer + range_size))
        self.device        = device
        self.dtype         = dtype
        self.vector_type   = vector_type
        self.d_model       = model.cfg.d_model

        tok = model.tokenizer
        self._pad_id = (
            tok.pad_token_id
            if tok.pad_token_id is not None
            else tok.eos_token_id
        )

        # ── 1. dummy token embeddings ─────────────────────────────────────────
        # Created only when vector_type != "residual_only" and num_positions > 0.
        use_dummy = (vector_type != "residual_only") and (num_positions > 0)
        if use_dummy:
            self.dummy_embeddings = nn.Parameter(
                torch.nn.init.normal_(
                    torch.empty(num_positions, self.d_model, dtype=torch.float32),
                    mean=0.0, std=0.02,
                ).to(device)
            )
        else:
            self.dummy_embeddings = nn.Parameter(
                torch.empty(0, self.d_model, dtype=torch.float32, device=device),
                requires_grad=False,
            )

        # ── 2. optional residual vectors per layer ────────────────────────────
        # num_positions=0 : 1 residual vector per layer (last real token)
        # num_positions=P : P+1 residual vectors per layer:
        #   index 0   → the colon token (last real token before dummies)
        #   index 1~P → the P dummy token positions
        # Zero init — neutral start.
        # Created (as zeros, requires_grad=False) even for "dummy_only" so that
        # make_hooks() can still return [] cleanly without special-casing.
        use_residual = (vector_type != "dummy_only") and (range_size > 0)
        n_inject = self._num_inject_positions
        n_res    = range_size * n_inject
        self.residual_vectors = nn.ParameterList([
            nn.Parameter(
                torch.zeros(self.d_model, dtype=torch.float32, device=device),
                requires_grad=use_residual,
            )
            for _ in range(n_res)
        ])

        label = self._label()
        n_trainable = sum(
            p.numel() for p in [self.dummy_embeddings] + list(self.residual_vectors.parameters())
            if p.requires_grad
        )
        print(
            f"[LearnedTV] init: {label}  "
            f"vector_type={vector_type}  "
            f"dummy_emb={num_positions if use_dummy else 0}  "
            f"residual_vecs={n_res if use_residual else 0}  "
            f"trainable_params={n_trainable:,}"
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    @property
    def _num_inject_positions(self) -> int:
        """
        Number of positions that receive residual injection.

        num_positions=0 → 1 position (last real token, original LTV behaviour)
        num_positions=P → P+1 positions:
            index 0   = colon token (last real token, seq_len - P - 1)
            index 1~P = P dummy token positions (seq_len - P .. seq_len - 1)
        """
        return 1 if self.num_positions == 0 else self.num_positions + 1

    def _label(self) -> str:
        if self.num_positions == 0:
            end = self.start_layer + self.range_size - 1
            return f"L={self.start_layer}~{end} P=0 (original LTV)"
        elif self.range_size > 0:
            end = self.start_layer + self.range_size - 1
            return f"L={self.start_layer}~{end} P={self.num_positions}"
        return f"P={self.num_positions} (pure dummy)"

    def _res_vec(self, layer_idx: int, pos_idx: int) -> nn.Parameter:
        return self.residual_vectors[layer_idx * self._num_inject_positions + pos_idx]

    # ── append dummy token ids ────────────────────────────────────────────────

    def append_dummy_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Append num_positions dummy token ids to the right of input_ids.
        When num_positions=0, returns input_ids unchanged.
        """
        if self.num_positions == 0:
            return input_ids
        B = input_ids.shape[0]
        dummy = torch.full(
            (B, self.num_positions), self._pad_id,
            dtype=input_ids.dtype, device=input_ids.device,
        )
        return torch.cat([input_ids, dummy], dim=1)

    # ── embedding hook ────────────────────────────────────────────────────────

    def make_embed_hook(self):
        """
        Return a hook_embed hook that replaces the last num_positions embeddings
        with self.dummy_embeddings.
        Returns None when:
          - num_positions=0  (no dummy tokens)
          - vector_type='residual_only'  (dummy tokens use pad embedding as-is)
        """
        if self.num_positions == 0:
            return None
        if self.vector_type == "residual_only":
            # Dummy token ids are appended but we keep their default pad embeddings;
            # only residual injection is active.
            return None

        P    = self.num_positions
        embs = self.dummy_embeddings   # (P, d_model)

        def hook_fn(embeddings, hook):
            f32 = embeddings.to(torch.float32)
            dummy_expanded = (
                embs.to(embeddings.device)
                    .unsqueeze(0)
                    .expand(f32.shape[0], -1, -1)   # (B, P, d_model)
            )
            result = torch.cat([f32[:, :-P, :], dummy_expanded], dim=1)
            return result.to(embeddings.dtype)

        return hook_fn

    # ── residual injection hooks (optional) ───────────────────────────────────

    def make_hooks(self, beta: float = 1.0) -> List:
        """
        Residual injection hooks.

        num_positions=0: inject at the last real token (seq_len-1) — original LTV.
        num_positions=P: inject at the P dummy token positions (seq_len-P .. seq_len-1).

        Returns [] when range_size == 0 or vector_type == 'dummy_only'.
        """
        if not self.layers or self.vector_type == "dummy_only":
            return []

        P_inject = self._num_inject_positions   # 1 when num_positions=0, else P
        P_dummy  = self.num_positions           # 0 or P
        hooks    = []

        for layer_idx, layer in enumerate(self.layers):
            vecs = [self._res_vec(layer_idx, p) for p in range(P_inject)]

            def _make_hook(vlist, b, p_dummy, p_inject):
                def hook_fn(resid_pre, hook):
                    seq_len = resid_pre.shape[1]
                    result  = resid_pre
                    for p, v in enumerate(vlist):
                        if p_dummy == 0:
                            # Original LTV: last real token
                            pos = seq_len - 1
                        else:
                            # Dummy token positions
                            pos = seq_len - p_inject + p
                        if not (0 <= pos < seq_len):
                            continue
                        delta   = (b * v).to(result.device).to(result.dtype)
                        new_pos = result[:, pos, :] + delta.unsqueeze(0)
                        result  = torch.cat(
                            [result[:, :pos, :],
                             new_pos.unsqueeze(1),
                             result[:, pos + 1:, :]],
                            dim=1,
                        )
                    return result
                return hook_fn

            hooks.append((
                f"blocks.{layer}.hook_resid_pre",
                _make_hook(vecs, beta, P_dummy, P_inject),
            ))

        return hooks

    # ── training ──────────────────────────────────────────────────────────────

    def train(
        self,
        experiment_data:      dict,
        num_experiments:      int,
        num_epochs:           int   = 5,
        lr:                   float = 1e-2,
        batch_size:           int   = 1,
        max_seq_len:          int   = 512,
        grad_clip:            float = 1.0,
        accumulate_steps:     int   = 1,
        num_examples:         Optional[int] = None,
        weight_decay:         float = 0.0,
        early_stop_patience:  int   = 3,
    ) -> None:
        """
        Train dummy_embeddings (and residual_vectors if range_size > 0).

        Data split: 8 : 1 : 1  (train : val : test), shuffled before splitting.
            - val  : used for early stopping and best-checkpoint selection.
            - test : evaluated once at the very end on the restored best params.

        Anti-overfitting:
            early_stop_patience  : stop after this many epochs with no val-loss
                                   improvement; 0 = disabled.
                                   Best parameters are always restored at the end.
            weight_decay         : L2 regularisation coefficient in AdamW.

        Forward pass per micro-batch:
            1. Tokenise + left-pad the prompt batch.
            2. Append num_positions dummy token ids on the right.
            3. Apply embed hook → last P embeddings become dummy_embeddings.
            4. Apply residual hooks (if range_size > 0) at dummy positions.
            5. CE loss on logits[:, -1, :] (last dummy token predicts answer).
            6. Back-prop into dummy_embeddings (and residual_vectors).

        Target tokens from experiment_data[exp]["steering_answers"] via
        BPE-correct tokenisation:
            full_ids = tok.encode(":" + ans, add_special_tokens=False)
            pre_ids  = tok.encode(":",       add_special_tokens=False)
            target   = full_ids[len(pre_ids)]   (fallback: tok.encode(ans)[0])
        """
        tok = self.model.tokenizer
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        # ── build (prompt, target_id) pairs ──────────────────────────────────
        all_examples:   List[str] = []
        all_target_ids: List[int] = []

        for exp in range(num_experiments):
            prompts = experiment_data[exp]["steering_examples"]
            answers = experiment_data[exp]["steering_answers"]
            all_examples.extend(prompts)
            for ans in answers:
                full_ids = tok.encode(":" + ans, add_special_tokens=False)
                pre_ids  = tok.encode(":",        add_special_tokens=False)
                if len(full_ids) > len(pre_ids):
                    all_target_ids.append(full_ids[len(pre_ids)])
                else:
                    all_target_ids.append(tok.encode(ans, add_special_tokens=False)[0])
        print('all_examples', len(all_examples))
        print(all_examples)
        if num_examples is not None and num_examples < len(all_examples):
            all_examples   = all_examples[:num_examples]
            all_target_ids = all_target_ids[:num_examples]

        # ── 8 : 1 : 1 train / val / test split ──────────────────────────────
        n_total = len(all_examples)
        # Ensure at least 1 sample in val and test when total >= 3
        n_test  = max(1, int(n_total * 0.1)) if n_total >= 3 else 0
        n_val   = max(1, int(n_total * 0.1)) if n_total >= 3 else 0
        n_train = n_total - n_val - n_test

        paired = list(zip(all_examples, all_target_ids))
        random.shuffle(paired)
        train_pairs = paired[:n_train]
        val_pairs   = paired[n_train: n_train + n_val]
        test_pairs  = paired[n_train + n_val:]

        train_examples   = [p[0] for p in train_pairs]
        train_target_ids = [p[1] for p in train_pairs]
        val_examples     = [p[0] for p in val_pairs]
        val_target_ids   = [p[1] for p in val_pairs]
        test_examples    = [p[0] for p in test_pairs]
        test_target_ids  = [p[1] for p in test_pairs]

        use_val = n_val > 0
        label     = self._label()
        eff_batch = batch_size * accumulate_steps
        print(
            f"[LearnedTV {label}] Split: "
            f"train={len(train_examples)} / val={len(val_examples)} / test={len(test_examples)}  "
            f"(8:1:1 of {n_total} total)\n"
            f"  epochs={num_epochs}, lr={lr}, wd={weight_decay}, "
            f"batch={batch_size}, accum={accumulate_steps} "
            f"(eff_batch={eff_batch}), "
            f"early_stop_patience={early_stop_patience if use_val and early_stop_patience > 0 else 'off'}"
        )

        # Optimise dummy_embeddings (when num_positions>0) + residual_vectors
        all_params = list(self.residual_vectors.parameters())
        if self.num_positions > 0 and self.vector_type != "residual_only":
            all_params = [self.dummy_embeddings] + all_params
        all_params = [p for p in all_params if p.requires_grad]
        n_trainable = sum(p.numel() for p in all_params)
        print(f"  [LearnedTV] Training {n_trainable:,} parameters ({len(all_params)} tensors)")
        optimizer = AdamW(all_params, lr=lr, weight_decay=weight_decay)

        # ── helper: evaluate loss on a fixed example list ────────────────────
        def _eval_loss(examples, target_ids) -> float:
            total_ce, n_total_tgt = 0.0, 0
            for i in range(0, len(examples), batch_size):
                batch_ex  = examples[i: i + batch_size]
                batch_tgt = target_ids[i: i + batch_size]
                enc = tok(
                    batch_ex,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                )
                inp = enc["input_ids"].to(self.device)
                inp = self.append_dummy_ids(inp)
                embed_hook     = self.make_embed_hook()
                residual_hooks = self.make_hooks(beta=1.0)
                fwd_hooks      = residual_hooks
                if embed_hook is not None:
                    fwd_hooks = [("hook_embed", embed_hook)] + fwd_hooks
                with self.model.hooks(fwd_hooks=fwd_hooks):
                    logits = self.model(inp)
                last_logits = logits[:, -1, :].float()
                del logits
                for b in range(inp.shape[0]):
                    log_p     = torch.log_softmax(last_logits[b], dim=-1)
                    total_ce += (-log_p[batch_tgt[b]]).item()
                    n_total_tgt += 1
            return total_ce / max(n_total_tgt, 1)

        # ── best-checkpoint state ─────────────────────────────────────────────
        best_val_loss   = float("inf")
        best_state      = [p.detach().cpu().clone() for p in all_params]
        no_improve_cnt  = 0

        prev_grad = torch.is_grad_enabled()
        torch.set_grad_enabled(True)
        self.model.eval()

        for epoch in range(num_epochs):
            indices = list(range(len(train_examples)))
            random.shuffle(indices)
            shuffled_examples   = [train_examples[i]   for i in indices]
            shuffled_target_ids = [train_target_ids[i] for i in indices]

            num_batches   = math.ceil(len(shuffled_examples) / batch_size)
            epoch_loss    = 0.0
            epoch_steps   = 0
            optimizer.zero_grad()
            accum_loss    = 0.0
            accum_targets = 0

            pbar = tqdm(
                range(num_batches),
                desc=f"  LTV {label} epoch {epoch+1}/{num_epochs}",
            )

            for bi in pbar:
                batch         = shuffled_examples[bi * batch_size : (bi+1) * batch_size]
                batch_tgt_ids = shuffled_target_ids[bi * batch_size : (bi+1) * batch_size]

                # Tokenise
                enc = tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                )
                input_ids = enc["input_ids"].to(self.device)

                # Append P dummy token ids (no-op when num_positions=0)
                input_ids = self.append_dummy_ids(input_ids)

                # Build hooks
                embed_hook     = self.make_embed_hook()
                residual_hooks = self.make_hooks(beta=1.0)
                fwd_hooks = residual_hooks
                if embed_hook is not None:
                    fwd_hooks = [("hook_embed", embed_hook)] + fwd_hooks

                with self.model.hooks(fwd_hooks=fwd_hooks):
                    logits = self.model(input_ids)              # (B, S+P, V)

                # Predict from last dummy token (position -1)
                last_logits = logits[:, -1, :].float()          # (B, V)
                del logits
                torch.cuda.empty_cache()

                total_ce  = torch.zeros(1, device=self.device)
                n_targets = 0
                for b in range(input_ids.shape[0]):
                    log_p    = torch.log_softmax(last_logits[b], dim=-1)
                    total_ce = total_ce - log_p[batch_tgt_ids[b]]
                    n_targets += 1

                loss = (
                    total_ce / (n_targets * accumulate_steps)
                    if n_targets > 0
                    else total_ce * 0.0
                )
                loss.backward()

                accum_loss    += loss.item() * accumulate_steps
                accum_targets += n_targets

                is_last_batch = (bi == num_batches - 1)
                is_accum_step = ((bi + 1) % accumulate_steps == 0)

                if is_accum_step or is_last_batch:
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(all_params, grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()

                    avg_loss    = accum_loss / max(accum_targets / batch_size, 1)
                    epoch_loss  += accum_loss
                    epoch_steps += 1
                    pbar.set_postfix(loss=f"{avg_loss:.4f}")

                    accum_loss    = 0.0
                    accum_targets = 0

            avg_train = epoch_loss / max(epoch_steps, 1)

            # ── validation & early stopping ───────────────────────────────────
            if use_val:
                with torch.no_grad():
                    val_loss = _eval_loss(val_examples, val_target_ids)

                improved = val_loss < best_val_loss - 1e-6
                if improved:
                    best_val_loss  = val_loss
                    best_state     = [p.detach().cpu().clone() for p in all_params]
                    no_improve_cnt = 0
                    tag = "✓ best"
                else:
                    no_improve_cnt += 1
                    tag = f"no improve {no_improve_cnt}/{early_stop_patience}" if early_stop_patience > 0 else ""

                print(
                    f"  [LTV {label}] epoch {epoch+1}/{num_epochs}  "
                    f"train_loss={avg_train:.4f}  val_loss={val_loss:.4f}  {tag}"
                )

                if early_stop_patience > 0 and no_improve_cnt >= early_stop_patience:
                    print(
                        f"  [LTV {label}] Early stop at epoch {epoch+1}: "
                        f"val_loss has not improved for {early_stop_patience} epochs."
                    )
                    break
            else:
                print(f"  [LTV {label}] epoch {epoch+1}/{num_epochs}  avg_loss={avg_train:.4f}")

        # ── restore best parameters ───────────────────────────────────────────
        if use_val:
            for p, saved in zip(all_params, best_state):
                p.data.copy_(saved.to(p.device))
            print(
                f"[LearnedTV {label}] Restored best parameters "
                f"(val_loss={best_val_loss:.4f})."
            )

        # ── final test-set evaluation ─────────────────────────────────────────
        if test_examples:
            with torch.no_grad():
                test_loss = _eval_loss(test_examples, test_target_ids)
            print(
                f"[LearnedTV {label}] Test loss (held-out): {test_loss:.4f}  "
                f"(n={len(test_examples)})"
            )

        torch.set_grad_enabled(prev_grad)
        print(f"[LearnedTV {label}] Training complete.")

    # ── serialisation ─────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "dummy_embeddings": self.dummy_embeddings.detach().cpu(),
            "residual_vectors": [v.detach().cpu() for v in self.residual_vectors],
            "num_positions":    self.num_positions,
            "start_layer":      self.start_layer,
            "range_size":       self.range_size,
            "d_model":          self.d_model,
        }, path)
        print(f"[LearnedTV] Saved ({self._label()}) to {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        if self.num_positions > 0:
            self.dummy_embeddings.data = ckpt["dummy_embeddings"].to(self.device)
        for i, v in enumerate(ckpt["residual_vectors"]):
            self.residual_vectors[i].data = v.to(self.device)
        print(f"[LearnedTV] Loaded ({self._label()}) from {path}")
