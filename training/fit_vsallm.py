#!/usr/bin/env python3
"""Standalone PyTorch trainer for vsaLLM (`training/fit_vsallm.py`) — vsaLLM-proposal.md §5 & §6.

Builds vsaLLM's OWN standalone vocabulary (`vocab.json`) and quantized int8+scale word-meaning table (`said`)
alongside quantized policy weights (`weights`) and `manifest.json` in a single self-contained `.zip` archive
loadable directly by `src/vsa/network.mjs` in Node and the browser Web Worker with 100% inference parity!

Key Phase-2 Upgrades:
  1. Exact JS/Browser architecture parity (`src/vsa/network.mjs`):
     - 2-pass bidirectional graph message propagation (`self.messages`) over each decision's active prefix edges
     - `byDependency` topological ordering & `gone` (`syntax.*`, `vm.evidence`) removal before causal Transformer blocks
     - Pre-LayerNorm `seq_out` fed to `self.keys`, post-`self.read` LayerNorm `state` fed to `self.write`
  2. Memory-safe binary shard streaming (`--shards-dir`) + **on-GPU bipolar HRR/MAP wire bundling** (`atoms_of_torch`)
     respecting `SOP_GPU_MEM_FRACTION=0.38` (`< 4 GiB` VRAM, `< 1 GB` CPU RAM for 100k+ conversations).
  3. Warmup + Cosine LR schedule, float32 spherical cosine unbinding, sealed-holdout evaluation after every epoch,
     and **uniform weight soup of the final 3 epochs** (averaging `E_k @ M_k.T` directly for `said`).
  4. Full Research Instrumentation logging: `loss`, `op_acc`, `arg_acc`, `full_step_acc`, `vsa_ppl`, `op_margin`, `role_margin`.
"""

from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import math
import os
import time
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def enforce_gpu_mem_fraction():
    if torch.cuda.is_available():
        frac_str = os.environ.get('SOP_GPU_MEM_FRACTION', '0.38')
        try:
            frac = min(0.40, max(0.05, float(frac_str)))
            torch.cuda.set_per_process_memory_fraction(frac)
        except Exception:
            pass


def seed_of(text: str) -> int:
    """Exact 32-bit FNV-1a hash matching `src/vsa/encoder.mjs` `seed()`."""
    h = 2166136261
    for c in text.encode('utf-8'):
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h or 1


def atoms_of(seeds: list[int] | np.ndarray, dim: int) -> np.ndarray:
    """Exact CPU bipolar {-1, +1} HRR/MAP atom generator matching `src/vsa/encoder.mjs` `atomBytes()`."""
    arr = np.asarray(seeds, dtype=np.uint32)
    words = np.arange(1, dim // 32 + 1, dtype=np.uint32) * np.uint32(0x9E3779B9)
    u = arr[:, None] ^ words[None, :]
    u = (u ^ (u >> np.uint32(16))) * np.uint32(0x7FEB352D)
    u = (u ^ (u >> np.uint32(15))) * np.uint32(0x846CA68B)
    u = u ^ (u >> np.uint32(16))
    bits = np.unpackbits(u.astype('<u4').view(np.uint8).reshape(len(arr), -1), axis=1, bitorder='little')
    bipolar = bits.astype(np.int8) * 2 - 1
    mask = (arr != 0)[:, None].astype(np.int8)
    return bipolar * mask


def atoms_of_torch(seeds_i64: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact on-GPU bipolar {-1, +1} HRR/MAP atom generator matching `src/vsa/encoder.mjs` `atomBytes()`."""
    device = seeds_i64.device
    mask32 = 0xFFFFFFFF
    words = (torch.arange(1, dim // 32 + 1, device=device, dtype=torch.int64) * 0x9E3779B9) & mask32
    u = (seeds_i64[:, None] ^ words[None, :]) & mask32
    u = ((u ^ (u >> 16)) * 0x7FEB352D) & mask32
    u = ((u ^ (u >> 15)) * 0x846CA68B) & mask32
    u = (u ^ (u >> 16)) & mask32
    shifts = torch.arange(32, device=device, dtype=torch.int64)[None, None, :]
    bits = ((u[:, :, None] >> shifts) & 1).reshape(seeds_i64.shape[0], dim)
    bipolar = bits.to(torch.float32) * 2.0 - 1.0
    nonzero = (seeds_i64 != 0).to(torch.float32)[:, None]
    return bipolar * nonzero


def bundle_pairs_on_device(
    num_cells: int,
    pair_cell_idx: torch.Tensor,
    pair_seeds: torch.Tensor,
    cell_pair_counts: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Compute exact normalized 1024-d VSA wire bundles on GPU per mini-batch without CPU dense storage!

    pair_cell_idx:    [P] int64 target cell index in `0 .. num_cells - 1`
    pair_seeds:       [P, 2] int64 `(role_seed, val_seed)` uint32 values
    cell_pair_counts: [num_cells] float32 pair counts per cell
    """
    device = pair_seeds.device
    out = torch.zeros((num_cells, dim), dtype=torch.float32, device=device)
    if pair_seeds.numel() == 0:
        return out
    uniq_seeds, inv = torch.unique(pair_seeds.reshape(-1), return_inverse=True)
    atom_table = atoms_of_torch(uniq_seeds, dim)
    inv2 = inv.view(-1, 2)
    bound = atom_table[inv2[:, 0]] * atom_table[inv2[:, 1]]
    out.index_add_(0, pair_cell_idx, bound)
    scale = cell_pair_counts.clamp_min(1.0).rsqrt().unsqueeze(-1)
    return out * scale


def propagate_messages(
    base_cells: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_role: torch.Tensor,
    messages_emb: nn.Embedding,
    passes: int = 2,
) -> torch.Tensor:
    """Exact 2-pass synchronous bidirectional graph message passing matching `src/vsa/propagation.mjs` `messages()`."""
    if edge_src.numel() == 0:
        return base_cells
    flat_base = base_cells.reshape(-1, base_cells.shape[-1])
    state = flat_base
    fwd = messages_emb(2 * edge_role)
    inv = messages_emb(2 * edge_role + 1)
    for _ in range(passes):
        delta = torch.zeros_like(flat_base)
        delta.index_add_(0, edge_src, state[edge_dst] * fwd)
        delta.index_add_(0, edge_dst, state[edge_src] * inv)
        state = flat_base + delta
    return state.view_as(base_cells)


class CausalBlock(nn.Module):
    def __init__(self, width: int, ff_width: int, head_dim: int = 64):
        super().__init__()
        assert width % head_dim == 0
        self.width = width
        self.head_dim = head_dim
        self.heads = width // head_dim
        self.ln1 = nn.LayerNorm(width)
        self.attn = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, ff_width),
            nn.GELU(),
            nn.Linear(ff_width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, width = x.shape
        qkv = self.attn(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, width)
        x = x + self.proj(y)
        x = x + self.mlp(self.ln2(x))
        return x


class VsaLlmPolicy(nn.Module):
    """Standalone VSA transformer policy matching `src/vsa/network.mjs` byte-for-byte."""

    mode = 'vsaLLM'

    def __init__(
        self,
        menu: dict,
        roles: list[int],
        vocab_size: int,
        width: int = 192,
        layers: int = 4,
        ff_width: int = 768,
        word_embed_dim: int = 256,
        arg_conditioning: str = 'none',
        contrastive_margin: float = 0.0,
        vsa_margin_weight: float = 0.0,
        enable_value_head: bool = False,
    ):
        super().__init__()
        assert arg_conditioning in ('none', 'successive'), f'Unsupported arg_conditioning: {arg_conditioning}'
        self.dim = int(menu['dim'])
        self.width = width
        self.constants = int(menu['constants'])
        self.arity = max(len(s) for s in menu['slots'])
        self.slot_counts = [len(s) for s in menu['slots']]
        self.arg_conditioning = arg_conditioning
        self.contrastive_margin = float(contrastive_margin)
        self.vsa_margin_weight = float(vsa_margin_weight)
        self.enable_value_head = bool(enable_value_head)
        opt_map = menu.get('optional') or {}
        self.slot_is_optional = [
            [k in (opt_map.get(op_name) or []) for k in ks] + [True] * (self.arity - len(ks))
            for op_name, ks in zip(menu['ops'], menu['slots'])
        ]

        self.messages = nn.Embedding(2 * (len(roles) + 1), width)
        nn.init.normal_(self.messages.weight, std=width ** -0.5)
        with torch.no_grad():
            self.messages.weight[:2].zero_()

        self.bundle = nn.Linear(self.dim, width, bias=False)
        self.word_pieces = nn.Embedding(vocab_size, word_embed_dim)
        nn.init.normal_(self.word_pieces.weight, std=0.04)
        with torch.no_grad():
            self.word_pieces.weight[0].zero_()
        self.meaning = nn.Linear(word_embed_dim, width, bias=False)

        self.start = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(CausalBlock(width, ff_width) for _ in range(layers))
        self.read = nn.LayerNorm(width)
        self.keys = nn.Linear(width, width)
        self.write = nn.Sequential(
            nn.Linear(width, ff_width),
            nn.GELU(),
            nn.Linear(ff_width, self.dim),
        )
        self.point = nn.Linear(width, self.dim)
        if self.arg_conditioning == 'successive':
            self.arg_step = nn.Sequential(
                nn.Linear(self.dim, width),
                nn.GELU(),
                nn.Linear(width, self.dim),
            )
            nn.init.normal_(self.arg_step[2].weight, std=0.02)
            nn.init.zeros_(self.arg_step[2].bias)
        if self.enable_value_head:
            self.value_head = nn.Linear(width, 1)
            nn.init.normal_(self.value_head.weight, std=0.02)
            nn.init.zeros_(self.value_head.bias)
        else:
            self.value_head = None
        self.sure = nn.Parameter(torch.tensor(math.log(24.0)))

        code = lambda texts: torch.from_numpy(
            atoms_of([seed_of(t) if t else 0 for t in texts], self.dim)
        ).float()
        kind = code(['rtype'])[0]
        tools = kind * code(['v' + (o or 'STOP') for o in menu['ops']])
        slot_tensors = torch.stack([
            code([f'r{json.dumps([o, k, "ref", 0], separators=(",", ":"))}' for k in ks] + [''] * (self.arity - len(ks)))
            for o, ks in zip(menu['ops'], menu['slots'])
        ])
        slot_active = torch.tensor(
            [[i < len(ks) for i in range(self.arity)] for ks in menu['slots']],
            dtype=torch.bool,
        )
        self.register_buffer('tools', tools, persistent=False)
        self.register_buffer('slots', slot_tensors, persistent=False)
        self.register_buffer('slot_active', slot_active, persistent=False)
        self.register_buffer('domain', torch.tensor(menu['domain'], dtype=torch.bool), persistent=False)

    def _encode_backbone(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        edge_src: torch.Tensor | None = None,
        edge_dst: torch.Tensor | None = None,
        edge_role: torch.Tensor | None = None,
        valid_cell_mask: torch.Tensor | None = None,
    ):
        word_vec = (self.word_pieces(piece_ids) * piece_mask.unsqueeze(-1)).sum(dim=2)
        has_words = (piece_mask.sum(dim=2, keepdim=True) > 0).to(wire_bundles.dtype)
        x = self.start(self.bundle(wire_bundles) + self.meaning(word_vec) * has_words)
        if valid_cell_mask is not None:
            x = x * valid_cell_mask.unsqueeze(-1).to(x.dtype)

        if edge_src is not None and edge_src.numel() > 0:
            x = propagate_messages(x, edge_src, edge_dst, edge_role, self.messages, passes=2)

        seq = x[:, self.constants:]
        for blk in self.blocks:
            seq = blk(seq)

        bsz = wire_bundles.shape[0]
        batch_idx = torch.arange(bsz, device=wire_bundles.device)
        # Exact `network.mjs` parity: `state` uses `norm('read', seq[step])`, while `keys` uses `[x[:, :S], seq]` (pre-`read`)!
        state = self.read(seq[batch_idx, decision_steps])
        all_cells = torch.cat([x[:, :self.constants], seq], dim=1)
        keys = self.keys(all_cells)
        return state, keys

    def forward_sequence(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        wire_types: torch.Tensor,
        target_ops: torch.Tensor | None = None,
        target_args: torch.Tensor | None = None,
        edge_src: torch.Tensor | None = None,
        edge_dst: torch.Tensor | None = None,
        edge_role: torch.Tensor | None = None,
        valid_cell_mask: torch.Tensor | None = None,
        return_value: bool = False,
    ):
        """
        wire_bundles:    [B, N, D] normalized VSA wire bundles (`constants` + active non-gone prefix cells)
        piece_ids:       [B, N, P] WordPiece IDs per cell
        piece_mask:      [B, N, P] float weights per piece
        decision_steps:  [B] index in `0 .. N - constants - 1` of the decision `[control=choose]` cell
        wire_types:      [B, N] integer class index per cell
        edge_src/dst/role: flat graph edges across `[B * N]` active prefix cells
        """
        bsz = wire_bundles.shape[0]
        batch_idx = torch.arange(bsz, device=wire_bundles.device)
        state, keys = self._encode_backbone(
            wire_bundles,
            piece_ids,
            piece_mask,
            decision_steps,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_role=edge_role,
            valid_cell_mask=valid_cell_mask,
        )

        with torch.autocast(wire_bundles.device.type, enabled=False):
            inv_sqrt_dim = self.dim ** -0.5
            call = F.normalize(self.write(state.float()), dim=-1)
            codes = F.normalize(self.point(keys.float()), dim=-1)
            tool_cos = (call @ self.tools.float().T) * inv_sqrt_dim
            val_logit = self.value_head(state.float()).squeeze(-1) if self.value_head is not None else None

            chosen_ops = tool_cos.argmax(dim=-1) if target_ops is None else target_ops
            allowed = self.domain[chosen_ops].gather(
                2, wire_types[:, None, :].expand(-1, self.arity, -1).long()
            )
            pos_grid = torch.arange(keys.shape[1], device=keys.device)[None, None, :]
            allowed = allowed & (pos_grid < (self.constants + decision_steps[:, None, None]))

            if self.arg_conditioning == 'successive':
                slot_vecs = self.slots[chosen_ops].float()
                active_slots = self.slot_active[chosen_ops]
                has_any_slots = active_slots[:, 0]
                op_vec = self.tools[chosen_ops].float() * inv_sqrt_dim
                op_updated = F.normalize(call + self.arg_step(op_vec), dim=-1)
                cur_call = torch.where(has_any_slots.unsqueeze(-1), op_updated, call)
                role_cos_list = []

                for si in range(self.arity):
                    s_vec = slot_vecs[:, si, :]
                    asked_si = cur_call * s_vec
                    rc_si = torch.bmm(asked_si.unsqueeze(1), codes.transpose(1, 2)).squeeze(1)
                    rc_si_masked = rc_si.masked_fill(~allowed[:, si, :], -1e4)
                    role_cos_list.append(rc_si_masked)

                    if si + 1 < self.arity:
                        if target_args is not None:
                            chosen_w = target_args[:, si]
                            has_w = (chosen_w >= 0) & active_slots[:, si]
                        else:
                            has_w = allowed[:, si, :].any(dim=-1) & active_slots[:, si]
                            chosen_w = rc_si_masked.argmax(dim=-1)
                        if has_w.any():
                            w_code = codes[batch_idx, chosen_w.clamp_min(0)]
                            bound_arg = s_vec * w_code
                            next_call = F.normalize(cur_call + self.arg_step(bound_arg), dim=-1)
                            cur_call = torch.where(has_w.unsqueeze(-1), next_call, cur_call)

                role_cos_masked = torch.stack(role_cos_list, dim=1)
            else:
                unbound = call[:, None, :] * self.slots[chosen_ops].float()
                role_cos = torch.bmm(unbound, codes.transpose(1, 2))
                role_cos_masked = role_cos.masked_fill(~allowed, -1e4)
        if return_value:
            return call, codes, tool_cos, role_cos_masked, allowed, val_logit
        return call, codes, tool_cos, role_cos_masked, allowed

    def supervised_loss_and_metrics(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        wire_types: torch.Tensor,
        gold_ops: torch.Tensor,
        gold_args: torch.Tensor,
        edge_src: torch.Tensor | None = None,
        edge_dst: torch.Tensor | None = None,
        edge_role: torch.Tensor | None = None,
        valid_cell_mask: torch.Tensor | None = None,
        value_targets: torch.Tensor | None = None,
    ):
        call, codes, tool_cos, role_cos, allowed, val_logit = self.forward_sequence(
            wire_bundles,
            piece_ids,
            piece_mask,
            decision_steps,
            wire_types,
            target_ops=gold_ops,
            target_args=gold_args,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_role=edge_role,
            valid_cell_mask=valid_cell_mask,
            return_value=True,
        )
        with torch.autocast(wire_bundles.device.type, enabled=False):
            bsz = len(gold_ops)
            b_idx_1d = torch.arange(bsz, device=gold_ops.device)
            rows = b_idx_1d[:, None]
            given = gold_args >= 0
            clamped_gold = gold_args.clamp_min(0)
            target_codes = codes.detach()[rows, clamped_gold] * (self.dim ** 0.5)
            gold_wire_vec = self.tools[gold_ops].float() + (
                self.slots[gold_ops].float() * target_codes * given.unsqueeze(-1)
            ).sum(dim=1)

            scale = self.sure.float().exp().clamp(4.0, 64.0)
            vec_loss = (1.0 - F.cosine_similarity(call, gold_wire_vec, dim=-1)).mean()
            op_loss = F.cross_entropy(tool_cos * scale, gold_ops)

            margin_loss = torch.zeros((), device=gold_ops.device)
            vsa_reg_loss = torch.zeros((), device=gold_ops.device)
            val_loss = torch.zeros((), device=gold_ops.device)
            beta = math.sqrt(self.dim)

            if given.any():
                active_scores = role_cos[given]
                active_gold = gold_args[given]
                scaled_scores = torch.where(active_scores > -9e3, active_scores * scale, active_scores)
                arg_loss = F.cross_entropy(scaled_scores, active_gold, reduction='sum') / bsz

                if self.contrastive_margin > 0.0:
                    active_allowed = allowed[given]
                    m_idx = torch.arange(active_scores.shape[0], device=gold_ops.device)
                    pos_cos = active_scores[m_idx, active_gold]
                    neg_mask = active_allowed.clone()
                    neg_mask[m_idx, active_gold] = False
                    has_competing = neg_mask.any(dim=-1)
                    if has_competing.any():
                        hardest_neg_cos = (
                            active_scores[has_competing]
                            .masked_fill(~neg_mask[has_competing], -1e4)
                            .max(dim=-1)
                            .values
                        )
                        margin_loss = (
                            F.relu(self.contrastive_margin - (pos_cos[has_competing] - hardest_neg_cos)).sum() / bsz
                        )
            else:
                arg_loss = torch.zeros((), device=gold_ops.device)

            # Optional Geometric VSA Resonance-Margin & Spherical Cleanup Entropy Regularizer (`--vsa-margin-weight`)
            if self.vsa_margin_weight > 0.0:
                num_ops = tool_cos.shape[-1]
                pos_op_cos = tool_cos[b_idx_1d, gold_ops]
                op_neg_mask = torch.ones_like(tool_cos, dtype=torch.bool)
                op_neg_mask[b_idx_1d, gold_ops] = False
                hardest_neg_op = tool_cos.masked_fill(~op_neg_mask, -1e4).max(dim=-1).values
                op_res_pen = F.relu(0.20 - (pos_op_cos - hardest_neg_op)).mean()
                op_probs_r = F.softmax(tool_cos * beta, dim=-1)
                op_ent_pen = (
                    -(op_probs_r * op_probs_r.clamp_min(1e-12).log()).sum(dim=-1).mean()
                    / math.log(max(2, num_ops))
                )
                role_res_pen = torch.zeros((), device=gold_ops.device)
                role_ent_pen = torch.zeros((), device=gold_ops.device)
                if given.any():
                    act_sc = role_cos[given]
                    act_g = gold_args[given]
                    act_al = allowed[given]
                    r_idx = torch.arange(act_sc.shape[0], device=gold_ops.device)
                    r_neg = act_al.clone()
                    r_neg[r_idx, act_g] = False
                    r_multi = r_neg.any(dim=-1)
                    if r_multi.any():
                        r_pos = act_sc[r_idx, act_g][r_multi]
                        r_hard = act_sc[r_multi].masked_fill(~r_neg[r_multi], -1e4).max(dim=-1).values
                        role_res_pen = F.relu(0.20 - (r_pos - r_hard)).mean()
                        rc_m = act_sc[r_multi]
                        r_cnt = (rc_m > -9e3).sum(dim=-1).float().clamp_min(2.0)
                        rp_m = F.softmax(torch.where(rc_m > -9e3, rc_m * beta, torch.full_like(rc_m, -1e9)), dim=-1)
                        role_ent_pen = (
                            -(rp_m * rp_m.clamp_min(1e-12).log()).sum(dim=-1) / r_cnt.log()
                        ).mean()
                vsa_reg_loss = self.vsa_margin_weight * (
                    0.5 * (op_res_pen + role_res_pen) + 0.15 * (op_ent_pen + role_ent_pen)
                )

            # Optional Scalar `value_head` (`Linear(width, 1)` + sigmoid) trajectory-resolution diagnostic objective
            if val_logit is not None:
                v_tgt = (
                    value_targets.to(val_logit.dtype)
                    if value_targets is not None
                    else torch.ones_like(val_logit)
                )
                val_loss = F.binary_cross_entropy_with_logits(val_logit, v_tgt) * 0.15

            loss = vec_loss + op_loss + arg_loss + margin_loss + vsa_reg_loss + val_loss

        with torch.no_grad():
            beta = math.sqrt(self.dim)
            probs = F.softmax(tool_cos * beta, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            op_vsa_ppl = entropy.exp().mean().item()
            top2_op = torch.topk(tool_cos, k=min(2, tool_cos.shape[-1]), dim=-1).values
            op_margin = (top2_op[:, 0] - top2_op[:, 1]).mean().item() if top2_op.shape[-1] > 1 else 1.0

            pred_ops = tool_cos.argmax(dim=-1)
            op_match = pred_ops == gold_ops
            op_acc = op_match.float().mean().item()

            if given.any():
                pred_args_tf = role_cos.argmax(dim=-1)
                arg_hits = (pred_args_tf == gold_args) | (~given)
                arg_acc = (pred_args_tf[given] == gold_args[given]).float().mean().item()
                full_step_acc = (op_match & arg_hits.all(dim=-1)).float().mean().item()

                # Role cosine resonance margin (top1 - top2 among allowed candidates) & discrete slot VSA perplexity
                active_rc = role_cos[given]
                valid_cnt = (active_rc > -9e3).sum(dim=-1)
                multi = valid_cnt >= 2
                if multi.any():
                    top2_r = torch.topk(active_rc[multi], k=2, dim=-1).values
                    role_margin = (top2_r[:, 0] - top2_r[:, 1]).mean().item()
                    rc_multi = active_rc[multi]
                    r_probs = F.softmax(torch.where(rc_multi > -9e3, rc_multi * beta, torch.full_like(rc_multi, -1e9)), dim=-1)
                    r_ent = -(r_probs * r_probs.clamp_min(1e-12).log()).sum(dim=-1)
                    slot_vsa_ppl = r_ent.exp().mean().item()
                else:
                    role_margin = 1.0
                    slot_vsa_ppl = 1.0
            else:
                arg_acc = 1.0
                full_step_acc = op_acc
                role_margin = 1.0
                slot_vsa_ppl = 1.0
            val_head_mean = torch.sigmoid(val_logit).mean().item() if val_logit is not None else 0.0

        return loss, {
            'vsa_ppl': op_vsa_ppl,
            'op_vsa_ppl': op_vsa_ppl,
            'slot_vsa_ppl': slot_vsa_ppl,
            'op_margin': op_margin,
            'role_margin': role_margin,
            'op_acc': op_acc,
            'arg_acc': arg_acc,
            'full_step_acc': full_step_acc,
            'vsa_reg_loss': float(vsa_reg_loss.item()),
            'val_head_loss': float(val_loss.item()),
            'val_head_mean': val_head_mean,
        }

    def _score_candidate_args(
        self,
        call: torch.Tensor,
        codes: torch.Tensor,
        cand_ops: torch.Tensor,
        cand_args: torch.Tensor,
    ) -> torch.Tensor:
        bsz = call.shape[0]
        batch_idx = torch.arange(bsz, device=call.device)
        inv_sqrt_dim = self.dim ** -0.5
        if self.arg_conditioning == 'successive':
            slot_vecs = self.slots[cand_ops].float()
            active_slots = self.slot_active[cand_ops]
            has_any_slots = active_slots[:, 0]
            op_vec = self.tools[cand_ops].float() * inv_sqrt_dim
            op_updated = F.normalize(call + self.arg_step(op_vec), dim=-1)
            cur_call = torch.where(has_any_slots.unsqueeze(-1), op_updated, call)
            slot_scores = []
            for si in range(self.arity):
                s_vec = slot_vecs[:, si, :]
                asked_si = cur_call * s_vec
                c_idx = cand_args[:, si].clamp_min(0)
                w_code = codes[batch_idx, c_idx]
                slot_scores.append((asked_si * w_code).sum(dim=-1))
                if si + 1 < self.arity:
                    has_w = (cand_args[:, si] >= 0) & active_slots[:, si]
                    if has_w.any():
                        bound_arg = s_vec * w_code
                        next_call = F.normalize(cur_call + self.arg_step(bound_arg), dim=-1)
                        cur_call = torch.where(has_w.unsqueeze(-1), next_call, cur_call)
            return torch.stack(slot_scores, dim=1)
        unbound = call[:, None, :] * self.slots[cand_ops].float()
        picked_codes = codes[batch_idx[:, None], cand_args.clamp_min(0)]
        return (unbound * picked_codes).sum(dim=-1)

    def pairwise_preference_loss_and_metrics(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        wire_types: torch.Tensor,
        chosen_ops: torch.Tensor,
        chosen_args: torch.Tensor,
        rejected_ops: torch.Tensor,
        rejected_args: torch.Tensor,
        value_targets: torch.Tensor | None = None,
        edge_src: torch.Tensor | None = None,
        edge_dst: torch.Tensor | None = None,
        edge_role: torch.Tensor | None = None,
        valid_cell_mask: torch.Tensor | None = None,
        margin: float = 0.15,
    ):
        state, keys = self._encode_backbone(
            wire_bundles,
            piece_ids,
            piece_mask,
            decision_steps,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_role=edge_role,
            valid_cell_mask=valid_cell_mask,
        )
        with torch.autocast(wire_bundles.device.type, enabled=False):
            bsz = wire_bundles.shape[0]
            batch_idx = torch.arange(bsz, device=wire_bundles.device)
            inv_sqrt_dim = self.dim ** -0.5
            call = F.normalize(self.write(state.float()), dim=-1)
            codes = F.normalize(self.point(keys.float()), dim=-1)
            tool_cos = (call @ self.tools.float().T) * inv_sqrt_dim

            s_op_chosen = tool_cos[batch_idx, chosen_ops]
            s_op_rejected = tool_cos[batch_idx, rejected_ops]
            s_arg_chosen = self._score_candidate_args(call, codes, chosen_ops, chosen_args)
            s_arg_rejected = self._score_candidate_args(call, codes, rejected_ops, rejected_args)

            same_op = chosen_ops == rejected_ops
            diff_slot_mask = (
                same_op.unsqueeze(-1)
                & (chosen_args >= 0)
                & (rejected_args >= 0)
                & (chosen_args != rejected_args)
            )
            diff_cnt = diff_slot_mask.sum(dim=-1).clamp_min(1).float()
            arg_chosen_mean = (s_arg_chosen * diff_slot_mask.float()).sum(dim=-1) / diff_cnt
            arg_rejected_mean = (s_arg_rejected * diff_slot_mask.float()).sum(dim=-1) / diff_cnt

            score_chosen = torch.where(same_op, arg_chosen_mean, s_op_chosen)
            score_rejected = torch.where(same_op, arg_rejected_mean, s_op_rejected)
            pref_loss = F.relu(margin - (score_chosen - score_rejected)).mean()

            val_loss = torch.zeros((), device=wire_bundles.device)
            val_mean = 0.0
            if self.value_head is not None and value_targets is not None:
                val_logit = self.value_head(state.float()).squeeze(-1)
                val_loss = F.binary_cross_entropy_with_logits(
                    val_logit, value_targets.to(val_logit.dtype)
                ) * 0.20
                val_mean = float(torch.sigmoid(val_logit.detach()).mean().item())

        with torch.no_grad():
            pref_acc = float((score_chosen > score_rejected).float().mean().item())
            pref_gap = float((score_chosen - score_rejected).mean().item())

        return pref_loss, val_loss, {
            'pref_loss': float(pref_loss.item()),
            'pref_acc': pref_acc,
            'pref_gap': pref_gap,
            'pref_val_loss': float(val_loss.item()),
            'pref_val_mean': val_mean,
        }

    def preference_margin_loss(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        wire_types: torch.Tensor,
        preferred_ops: torch.Tensor,
        rejected_ops: torch.Tensor,
        margin: float = 0.15,
    ) -> torch.Tensor:
        arity_zeros = torch.full((len(preferred_ops), self.arity), -1, dtype=torch.long, device=preferred_ops.device)
        p_loss, _, _ = self.pairwise_preference_loss_and_metrics(
            wire_bundles,
            piece_ids,
            piece_mask,
            decision_steps,
            wire_types,
            chosen_ops=preferred_ops,
            chosen_args=arity_zeros,
            rejected_ops=rejected_ops,
            rejected_args=arity_zeros,
            margin=margin,
        )
        return p_loss


def export_vsallm_archive(
    model: VsaLlmPolicy | None,
    menu: dict,
    wires: list,
    roles: list[int],
    vocab: list[str],
    archive_path: Path,
    untrained: bool = False,
    custom_state_np: dict[str, np.ndarray] | None = None,
    custom_projected_said_np: np.ndarray | None = None,
    width_override: int | None = None,
    extra_manifest: dict | None = None,
):
    """Export standalone quantized `.zip` archive (`manifest.json`, `weights`, `said`, `vocab.json`)."""
    excluded_prefixes = ('word_pieces.', 'meaning.', 'sure')
    if custom_state_np is not None:
        state = {k: v for k, v in custom_state_np.items() if not k.startswith(excluded_prefixes)}
    else:
        assert model is not None
        state = {
            k: v.detach().cpu().float().numpy()
            for k, v in model.state_dict().items()
            if not k.startswith(excluded_prefixes)
        }

    body = bytearray()
    tensors_meta = {}
    for key, arr in state.items():
        tensors_meta[key] = {'offset': len(body), 'shape': list(arr.shape)}
        if arr.ndim == 1:
            body.extend(arr.astype('<f4').tobytes())
        else:
            scale = np.maximum(np.abs(arr).max(axis=1, keepdims=True), 1e-12) / 127.0
            q = np.rint(arr / scale).clip(-127, 127).astype('i1')
            body.extend(scale.astype('<f4').tobytes())
            body.extend(q.tobytes())
        assert len(body) % 4 == 0, f'Misaligned tensor {key}'

    if custom_projected_said_np is not None:
        projected = custom_projected_said_np
    else:
        assert model is not None
        with torch.no_grad():
            projected = (model.word_pieces.weight.detach() @ model.meaning.weight.detach().T).cpu().float().numpy()

    w_scale = np.maximum(np.abs(projected).max(axis=1, keepdims=True), 1e-12) / 127.0
    w_quant = np.rint(projected / w_scale).clip(-127, 127).astype('i1')
    said_bytes = w_scale.astype('<f4').tobytes() + w_quant.tobytes()

    width = width_override if width_override is not None else (model.width if model is not None else projected.shape[1])
    inferred_arg_cond = (
        model.arg_conditioning
        if model is not None
        else ('successive' if 'arg_step.0.weight' in tensors_meta else 'none')
    )
    has_val_head = 'value_head.weight' in tensors_meta
    manifest = {
        'mode': 'vsaLLM',
        'contract': 'vsaLLM-v1',
        'untrained': bool(untrained),
        'dataset': menu['dataset'],
        'variant': 'twice',
        'argConditioning': inferred_arg_cond,
        'order': 'links',
        'holes': True,
        'wires': wires,
        'roles': roles,
        'tensors': tensors_meta,
        'said': {
            'pieces': len(vocab),
            'width': int(width),
            'shared': False,
            'inferredSummary': True,
        },
        **({'hasValueHead': True} if has_val_head else {}),
        **(extra_manifest or {}),
    }

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, 'w') as zf:
        zf.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('weights', bytes(body), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('said', said_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('vocab.json', json.dumps(vocab, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    return {'archive': str(archive_path), 'bytes': archive_path.stat().st_size, 'sha256': sha}


class BinaryShardDataset:
    """Memory-mapped binary shard loader (`< 600 MB` RAM for 100k+ conversations).

    Prepares exact prefix snapshots per decision step (`0 .. step_pos` with `gone` cells removed
    and `byDependency` ordering applied) and leaves 1024-d bipolar HRR bundling strictly to the GPU!
    """

    def __init__(self, shards_dir: Path, menu: dict, const_cells: list[dict]):
        self.shards_dir = shards_dir
        self.n_const = int(menu['constants'])
        self.arity = max(len(s) for s in menu['slots'])
        self.const_types = np.array(
            [max(0, menu['classes'].index(pub['type'])) if pub['type'] in menu['classes'] else 0 for pub in menu['public']],
            dtype=np.int64,
        )

        # Constant cell `(role_seed, val_seed)` pairs & edges (bundled once on GPU at fit start!)
        c_pair_list = []
        c_pair_cell_idx = []
        c_pair_counts = np.zeros(self.n_const, dtype=np.float32)
        c_edges = []
        for ci in range(self.n_const):
            cell = const_cells[ci] if ci < len(const_cells) else {'pairs': [], 'edges': []}
            ps = cell.get('pairs', [])
            c_pair_counts[ci] = len(ps)
            for r, v in ps:
                c_pair_cell_idx.append(ci)
                c_pair_list.append((int(r) & 0xFFFFFFFF, int(v) & 0xFFFFFFFF))
            for to, r_idx in cell.get('edges', []):
                c_edges.append((ci, int(to), int(r_idx)))

        self.const_pair_cell_idx = np.asarray(c_pair_cell_idx, dtype=np.int64)
        self.const_pair_seeds = (
            np.asarray(c_pair_list, dtype=np.int64) if c_pair_list else np.zeros((0, 2), dtype=np.int64)
        )
        self.const_pair_counts = c_pair_counts
        self.const_edges = np.asarray(c_edges, dtype=np.int64) if c_edges else np.zeros((0, 3), dtype=np.int64)

        texts_meta = json.loads((shards_dir / 'texts.meta.json').read_text())
        self.max_pieces = int(texts_meta['maxPieces'])
        n_texts = int(texts_meta['uniqueTexts'])
        texts_mm = np.memmap(shards_dir / 'texts.bin', dtype=np.uint8, mode='r')
        s_pids = texts_meta['sections']['piece_ids']
        s_pwts = texts_meta['sections']['piece_wts']
        self.text_piece_ids = np.frombuffer(
            texts_mm, dtype='<i4', count=s_pids['length'], offset=s_pids['offset']
        ).reshape(n_texts, self.max_pieces)
        self.text_piece_wts = np.frombuffer(
            texts_mm, dtype='<f4', count=s_pwts['length'], offset=s_pwts['offset']
        ).reshape(n_texts, self.max_pieces)

        manifest = json.loads((shards_dir / 'manifest.json').read_text())
        self.shards = []
        ref_list = []  # (shard_idx, dec_local_idx, approx_active_len)

        for s_idx, s_info in enumerate(manifest['shards']):
            meta = json.loads((shards_dir / s_info['metaFile']).read_text())
            mm = np.memmap(shards_dir / s_info['binFile'], dtype=np.uint8, mode='r')
            sec = meta['sections']

            def view(name, dt):
                info = sec[name]
                return np.frombuffer(mm, dtype=dt, count=info['length'], offset=info['offset'])

            stride = int(meta['decisionStride'])
            decs = view('decisions', '<i4').reshape(meta['decisions'], stride)
            ep_starts = view('ep_cell_starts', '<i4')
            shard_obj = {
                'mm': mm,
                'ep_cell_starts': ep_starts,
                'ep_order_starts': view('ep_order_starts', '<i4'),
                'dep_orders': view('dep_orders', '<i4'),
                'cell_gone': view('cell_gone', 'u1'),
                'cell_types': view('cell_types', '<u2'),
                'cell_text_ids': view('cell_text_ids', '<i4'),
                'cell_pair_starts': view('cell_pair_starts', '<i4'),
                'pairs': view('pairs', '<u4').reshape(-1, 2),
                'cell_edge_starts': view('cell_edge_starts', '<i4'),
                'edges': view('edges', '<i4').reshape(-1, 2),
                'decisions': decs,
            }
            self.shards.append(shard_obj)
            for d_i in range(len(decs)):
                ref_list.append((s_idx, d_i, int(decs[d_i, 1]) + 1))

        self.index = np.asarray(ref_list, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.index)

    def collate_batch(self, batch_indices: np.ndarray, const_bundles_gpu: torch.Tensor, device: torch.device):
        bsz = len(batch_indices)
        n_const = self.n_const
        max_p = self.max_pieces

        # Gather per-sample compact prefix snapshots
        snaps = []
        max_active_seq = 1
        total_seq_cells = 0

        for idx in batch_indices:
            s_idx, d_i, _ = self.index[idx]
            sh = self.shards[int(s_idx)]
            dec = sh['decisions'][int(d_i)]
            ep_i = int(dec[0])
            step_pos = int(dec[1])
            gold_op = int(dec[2])
            raw_gold_args = dec[3:3 + self.arity]

            c0 = int(sh['ep_cell_starts'][ep_i])
            o0 = int(sh['ep_order_starts'][ep_i])
            o1 = int(sh['ep_order_starts'][ep_i + 1])
            ep_order = sh['dep_orders'][o0:o1]
            active_local = ep_order[ep_order <= step_pos]
            m_seq = len(active_local)
            if m_seq > max_active_seq:
                max_active_seq = m_seq

            # Map original circuit address `0 .. n_const + step_pos` -> compact snapshot position `0 .. n_const + m_seq - 1`
            old_to_new = np.full(n_const + step_pos + 1, -1, dtype=np.int32)
            old_to_new[:n_const] = np.arange(n_const, dtype=np.int32)
            for k, loc_c in enumerate(active_local):
                old_to_new[n_const + int(loc_c)] = n_const + k

            remapped_args = np.full(self.arity, -1, dtype=np.int64)
            for a_i in range(len(raw_gold_args)):
                ga = int(raw_gold_args[a_i])
                if ga >= 0:
                    remapped_args[a_i] = int(old_to_new[ga])

            snaps.append((sh, c0, active_local, old_to_new, gold_op, remapped_args))
            total_seq_cells += m_seq

        width_n = n_const + max_active_seq
        b_pids = np.zeros((bsz, width_n, max_p), dtype=np.int64)
        b_pwts = np.zeros((bsz, width_n, max_p), dtype=np.float32)
        b_types = np.zeros((bsz, width_n), dtype=np.int64)
        b_types[:, :n_const] = self.const_types[None, :]
        b_valid = np.zeros((bsz, width_n), dtype=bool)
        b_valid[:, :n_const] = True
        b_steps = np.zeros(bsz, dtype=np.int64)
        b_ops = np.zeros(bsz, dtype=np.int64)
        b_args = np.full((bsz, self.arity), -1, dtype=np.int64)

        # Flat arrays for single-shot on-GPU HRR bundling of all active sequence cells in this mini-batch!
        seq_cell_batch_pos = np.empty((total_seq_cells, 2), dtype=np.int64)
        seq_cell_pair_counts = np.zeros(total_seq_cells, dtype=np.float32)
        pair_chunks_seeds = []
        pair_chunks_cell = []
        edge_src_list = []
        edge_dst_list = []
        edge_role_list = []

        flat_cell_cursor = 0
        for bi, (sh, c0, active_local, old_to_new, gold_op, remapped_args) in enumerate(snaps):
            m_seq = len(active_local)
            b_steps[bi] = m_seq - 1
            b_ops[bi] = gold_op
            b_args[bi] = remapped_args
            b_valid[bi, n_const:n_const + m_seq] = True
            base_flat = bi * width_n

            if len(self.const_edges):
                edge_src_list.append(self.const_edges[:, 0] + base_flat)
                edge_dst_list.append(self.const_edges[:, 1] + base_flat)
                edge_role_list.append(self.const_edges[:, 2])

            abs_cells = c0 + active_local
            b_types[bi, n_const:n_const + m_seq] = sh['cell_types'][abs_cells]
            tids = sh['cell_text_ids'][abs_cells]
            has_t = tids >= 0
            if np.any(has_t):
                pos_t = np.flatnonzero(has_t)
                valid_tids = tids[pos_t]
                b_pids[bi, n_const + pos_t] = self.text_piece_ids[valid_tids]
                b_pwts[bi, n_const + pos_t] = self.text_piece_wts[valid_tids]

            p_starts = sh['cell_pair_starts']
            e_starts = sh['cell_edge_starts']
            sh_pairs = sh['pairs']
            sh_edges = sh['edges']

            for k in range(m_seq):
                ac = int(abs_cells[k])
                seq_cell_batch_pos[flat_cell_cursor, 0] = bi
                seq_cell_batch_pos[flat_cell_cursor, 1] = n_const + k

                ps0, ps1 = int(p_starts[ac]), int(p_starts[ac + 1])
                cnt = ps1 - ps0
                seq_cell_pair_counts[flat_cell_cursor] = cnt
                if cnt > 0:
                    pair_chunks_seeds.append(sh_pairs[ps0:ps1])
                    pair_chunks_cell.append(np.full(cnt, flat_cell_cursor, dtype=np.int64))

                es0, es1 = int(e_starts[ac]), int(e_starts[ac + 1])
                if es1 > es0:
                    ce = sh_edges[es0:es1]
                    targets_new = old_to_new[ce[:, 0]]
                    keep_e = targets_new >= 0
                    if np.any(keep_e):
                        src_node = base_flat + n_const + k
                        dst_nodes = base_flat + targets_new[keep_e]
                        roles_e = ce[keep_e, 1]
                        edge_src_list.append(np.full(len(dst_nodes), src_node, dtype=np.int64))
                        edge_dst_list.append(dst_nodes.astype(np.int64))
                        edge_role_list.append(roles_e.astype(np.int64))

                flat_cell_cursor += 1

        if pair_chunks_seeds:
            all_pair_seeds = torch.from_numpy(np.concatenate(pair_chunks_seeds, axis=0).astype(np.int64)).to(device)
            all_pair_cells = torch.from_numpy(np.concatenate(pair_chunks_cell, axis=0)).to(device)
        else:
            all_pair_seeds = torch.zeros((0, 2), dtype=torch.int64, device=device)
            all_pair_cells = torch.zeros((0,), dtype=torch.int64, device=device)

        seq_bundles_flat = bundle_pairs_on_device(
            total_seq_cells,
            all_pair_cells,
            all_pair_seeds,
            torch.from_numpy(seq_cell_pair_counts).to(device),
            const_bundles_gpu.shape[-1],
        )

        dim = const_bundles_gpu.shape[-1]
        wire_bundles = torch.zeros((bsz, width_n, dim), dtype=torch.float32, device=device)
        wire_bundles[:, :n_const, :] = const_bundles_gpu[None, :, :]
        b_pos_t = torch.from_numpy(seq_cell_batch_pos).to(device)
        wire_bundles[b_pos_t[:, 0], b_pos_t[:, 1]] = seq_bundles_flat

        if edge_src_list:
            e_src_t = torch.from_numpy(np.concatenate(edge_src_list)).to(device)
            e_dst_t = torch.from_numpy(np.concatenate(edge_dst_list)).to(device)
            e_role_t = torch.from_numpy(np.concatenate(edge_role_list)).to(device)
        else:
            e_src_t = torch.zeros((0,), dtype=torch.int64, device=device)
            e_dst_t = e_src_t
            e_role_t = e_src_t

        return {
            'wire_bundles': wire_bundles,
            'piece_ids': torch.from_numpy(b_pids).to(device),
            'piece_mask': torch.from_numpy(b_pwts).to(device),
            'decision_steps': torch.from_numpy(b_steps).to(device),
            'wire_types': torch.from_numpy(b_types).to(device),
            'valid_cell_mask': torch.from_numpy(b_valid).to(device),
            'gold_ops': torch.from_numpy(b_ops).to(device),
            'gold_args': torch.from_numpy(b_args).to(device),
            'edge_src': e_src_t,
            'edge_dst': e_dst_t,
            'edge_role': e_role_t,
        }


class PreferenceShardDataset:
    """Memory-mapped pairwise preference shard loader (`runs/pack-runc/prefs/`) with on-GPU HRR bundling."""

    def __init__(self, prefs_dir: Path, menu: dict, const_cells: list[dict]):
        self.prefs_dir = prefs_dir
        self.n_const = int(menu['constants'])
        self.arity = max(len(s) for s in menu['slots'])
        self.const_types = np.array(
            [max(0, menu['classes'].index(pub['type'])) if pub['type'] in menu['classes'] else 0 for pub in menu['public']],
            dtype=np.int64,
        )
        c_edges = []
        for ci in range(self.n_const):
            cell = const_cells[ci] if ci < len(const_cells) else {'pairs': [], 'edges': []}
            for to, r_idx in cell.get('edges', []):
                c_edges.append((ci, int(to), int(r_idx)))
        self.const_edges = np.asarray(c_edges, dtype=np.int64) if c_edges else np.zeros((0, 3), dtype=np.int64)

        texts_meta = json.loads((prefs_dir / 'texts.meta.json').read_text())
        self.max_pieces = int(texts_meta['maxPieces'])
        n_texts = int(texts_meta['uniqueTexts'])
        texts_mm = np.memmap(prefs_dir / 'texts.bin', dtype=np.uint8, mode='r')
        s_pids = texts_meta['sections']['piece_ids']
        s_pwts = texts_meta['sections']['piece_wts']
        self.text_piece_ids = (
            np.frombuffer(texts_mm, dtype='<i4', count=s_pids['length'], offset=s_pids['offset']).reshape(n_texts, self.max_pieces)
            if n_texts > 0
            else np.zeros((0, self.max_pieces), dtype=np.int32)
        )
        self.text_piece_wts = (
            np.frombuffer(texts_mm, dtype='<f4', count=s_pwts['length'], offset=s_pwts['offset']).reshape(n_texts, self.max_pieces)
            if n_texts > 0
            else np.zeros((0, self.max_pieces), dtype=np.float32)
        )

        manifest = json.loads((prefs_dir / 'manifest.json').read_text())
        self.reasons = manifest.get('reasons', [])
        self.reason_counts = manifest.get('reasonCounts', {})
        self.shards = []
        ref_list = []

        for s_idx, s_info in enumerate(manifest['shards']):
            meta = json.loads((prefs_dir / s_info['metaFile']).read_text())
            mm = np.memmap(prefs_dir / s_info['binFile'], dtype=np.uint8, mode='r')
            sec = meta['sections']

            def view(name, dt):
                info = sec[name]
                return np.frombuffer(mm, dtype=dt, count=info['length'], offset=info['offset'])

            stride = int(meta['preferenceStride'])
            prefs = view('preferences', '<i4').reshape(meta['preferences'], stride)
            shard_obj = {
                'mm': mm,
                'ep_cell_starts': view('ep_cell_starts', '<i4'),
                'ep_order_starts': view('ep_order_starts', '<i4'),
                'dep_orders': view('dep_orders', '<i4'),
                'cell_gone': view('cell_gone', 'u1'),
                'cell_types': view('cell_types', '<u2'),
                'cell_text_ids': view('cell_text_ids', '<i4'),
                'cell_pair_starts': view('cell_pair_starts', '<i4'),
                'pairs': view('pairs', '<u4').reshape(-1, 2),
                'cell_edge_starts': view('cell_edge_starts', '<i4'),
                'edges': view('edges', '<i4').reshape(-1, 2),
                'preferences': prefs,
            }
            self.shards.append(shard_obj)
            for p_i in range(len(prefs)):
                ref_list.append((s_idx, p_i, int(prefs[p_i, 1]) + 1))

        self.index = np.asarray(ref_list, dtype=np.int32) if ref_list else np.zeros((0, 3), dtype=np.int32)

    def __len__(self) -> int:
        return len(self.index)

    def collate_batch(self, batch_indices: np.ndarray, const_bundles_gpu: torch.Tensor, device: torch.device):
        bsz = len(batch_indices)
        n_const = self.n_const
        max_p = self.max_pieces
        arity = self.arity

        snaps = []
        max_active_seq = 1
        total_seq_cells = 0

        for idx in batch_indices:
            s_idx, p_i, _ = self.index[idx]
            sh = self.shards[int(s_idx)]
            prow = sh['preferences'][int(p_i)]
            ep_i = int(prow[0])
            step_pos = int(prow[1])
            chosen_op = int(prow[2])
            raw_chosen_args = prow[3:3 + arity]
            rej_op = int(prow[3 + arity])
            raw_rej_args = prow[4 + arity:4 + 2 * arity]
            val_x1000 = int(prow[5 + 2 * arity])

            c0 = int(sh['ep_cell_starts'][ep_i])
            o0 = int(sh['ep_order_starts'][ep_i])
            o1 = int(sh['ep_order_starts'][ep_i + 1])
            ep_order = sh['dep_orders'][o0:o1]
            active_local = ep_order[ep_order <= step_pos]
            m_seq = len(active_local)
            if m_seq > max_active_seq:
                max_active_seq = m_seq

            old_to_new = np.full(n_const + step_pos + 1, -1, dtype=np.int32)
            old_to_new[:n_const] = np.arange(n_const, dtype=np.int32)
            for k, loc_c in enumerate(active_local):
                old_to_new[n_const + int(loc_c)] = n_const + k

            c_args = np.full(arity, -1, dtype=np.int64)
            r_args = np.full(arity, -1, dtype=np.int64)
            for a_i in range(arity):
                ca = int(raw_chosen_args[a_i])
                if ca >= 0:
                    c_args[a_i] = int(old_to_new[ca])
                ra = int(raw_rej_args[a_i])
                if ra >= 0:
                    r_args[a_i] = int(old_to_new[ra])

            snaps.append((sh, c0, active_local, old_to_new, chosen_op, c_args, rej_op, r_args, val_x1000 / 1000.0))
            total_seq_cells += m_seq

        width_n = n_const + max_active_seq
        b_pids = np.zeros((bsz, width_n, max_p), dtype=np.int64)
        b_pwts = np.zeros((bsz, width_n, max_p), dtype=np.float32)
        b_types = np.zeros((bsz, width_n), dtype=np.int64)
        b_types[:, :n_const] = self.const_types[None, :]
        b_valid = np.zeros((bsz, width_n), dtype=bool)
        b_valid[:, :n_const] = True
        b_steps = np.zeros(bsz, dtype=np.int64)
        b_c_ops = np.zeros(bsz, dtype=np.int64)
        b_c_args = np.full((bsz, arity), -1, dtype=np.int64)
        b_r_ops = np.zeros(bsz, dtype=np.int64)
        b_r_args = np.full((bsz, arity), -1, dtype=np.int64)
        b_vals = np.ones(bsz, dtype=np.float32)

        seq_cell_batch_pos = np.empty((total_seq_cells, 2), dtype=np.int64)
        seq_cell_pair_counts = np.zeros(total_seq_cells, dtype=np.float32)
        pair_chunks_seeds = []
        pair_chunks_cell = []
        edge_src_list = []
        edge_dst_list = []
        edge_role_list = []

        flat_cell_cursor = 0
        for bi, (sh, c0, active_local, old_to_new, chosen_op, c_args, rej_op, r_args, v_tgt) in enumerate(snaps):
            m_seq = len(active_local)
            b_steps[bi] = m_seq - 1
            b_c_ops[bi] = chosen_op
            b_c_args[bi] = c_args
            b_r_ops[bi] = rej_op
            b_r_args[bi] = r_args
            b_vals[bi] = v_tgt
            b_valid[bi, n_const:n_const + m_seq] = True
            base_flat = bi * width_n

            if len(self.const_edges):
                edge_src_list.append(self.const_edges[:, 0] + base_flat)
                edge_dst_list.append(self.const_edges[:, 1] + base_flat)
                edge_role_list.append(self.const_edges[:, 2])

            abs_cells = c0 + active_local
            b_types[bi, n_const:n_const + m_seq] = sh['cell_types'][abs_cells]
            tids = sh['cell_text_ids'][abs_cells]
            has_t = tids >= 0
            if np.any(has_t):
                pos_t = np.flatnonzero(has_t)
                valid_tids = tids[pos_t]
                b_pids[bi, n_const + pos_t] = self.text_piece_ids[valid_tids]
                b_pwts[bi, n_const + pos_t] = self.text_piece_wts[valid_tids]

            p_starts = sh['cell_pair_starts']
            e_starts = sh['cell_edge_starts']
            sh_pairs = sh['pairs']
            sh_edges = sh['edges']

            for k in range(m_seq):
                ac = int(abs_cells[k])
                seq_cell_batch_pos[flat_cell_cursor, 0] = bi
                seq_cell_batch_pos[flat_cell_cursor, 1] = n_const + k

                ps0, ps1 = int(p_starts[ac]), int(p_starts[ac + 1])
                cnt = ps1 - ps0
                seq_cell_pair_counts[flat_cell_cursor] = cnt
                if cnt > 0:
                    pair_chunks_seeds.append(sh_pairs[ps0:ps1])
                    pair_chunks_cell.append(np.full(cnt, flat_cell_cursor, dtype=np.int64))

                es0, es1 = int(e_starts[ac]), int(e_starts[ac + 1])
                if es1 > es0:
                    ce = sh_edges[es0:es1]
                    targets_new = old_to_new[ce[:, 0]]
                    keep_e = targets_new >= 0
                    if np.any(keep_e):
                        src_node = base_flat + n_const + k
                        dst_nodes = base_flat + targets_new[keep_e]
                        roles_e = ce[keep_e, 1]
                        edge_src_list.append(np.full(len(dst_nodes), src_node, dtype=np.int64))
                        edge_dst_list.append(dst_nodes.astype(np.int64))
                        edge_role_list.append(roles_e.astype(np.int64))

                flat_cell_cursor += 1

        if pair_chunks_seeds:
            all_pair_seeds = torch.from_numpy(np.concatenate(pair_chunks_seeds, axis=0).astype(np.int64)).to(device)
            all_pair_cells = torch.from_numpy(np.concatenate(pair_chunks_cell, axis=0)).to(device)
        else:
            all_pair_seeds = torch.zeros((0, 2), dtype=torch.int64, device=device)
            all_pair_cells = torch.zeros((0,), dtype=torch.int64, device=device)

        dim = const_bundles_gpu.shape[-1]
        seq_bundles_flat = bundle_pairs_on_device(
            total_seq_cells,
            all_pair_cells,
            all_pair_seeds,
            torch.from_numpy(seq_cell_pair_counts).to(device),
            dim,
        )
        wire_bundles = torch.zeros((bsz, width_n, dim), dtype=torch.float32, device=device)
        wire_bundles[:, :n_const, :] = const_bundles_gpu[None, :, :]
        b_pos_t = torch.from_numpy(seq_cell_batch_pos).to(device)
        wire_bundles[b_pos_t[:, 0], b_pos_t[:, 1]] = seq_bundles_flat

        if edge_src_list:
            e_src_t = torch.from_numpy(np.concatenate(edge_src_list)).to(device)
            e_dst_t = torch.from_numpy(np.concatenate(edge_dst_list)).to(device)
            e_role_t = torch.from_numpy(np.concatenate(edge_role_list)).to(device)
        else:
            e_src_t = torch.zeros((0,), dtype=torch.int64, device=device)
            e_dst_t = e_src_t
            e_role_t = e_src_t

        return {
            'wire_bundles': wire_bundles,
            'piece_ids': torch.from_numpy(b_pids).to(device),
            'piece_mask': torch.from_numpy(b_pwts).to(device),
            'decision_steps': torch.from_numpy(b_steps).to(device),
            'wire_types': torch.from_numpy(b_types).to(device),
            'valid_cell_mask': torch.from_numpy(b_valid).to(device),
            'chosen_ops': torch.from_numpy(b_c_ops).to(device),
            'chosen_args': torch.from_numpy(b_c_args).to(device),
            'rejected_ops': torch.from_numpy(b_r_ops).to(device),
            'rejected_args': torch.from_numpy(b_r_args).to(device),
            'value_targets': torch.from_numpy(b_vals).to(device),
            'edge_src': e_src_t,
            'edge_dst': e_dst_t,
            'edge_role': e_role_t,
        }


def evaluate_dataset(
    model: VsaLlmPolicy,
    dataset: BinaryShardDataset,
    const_bundles_gpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    order = np.argsort(dataset.index[:, 2], kind='stable')
    totals = {
        'loss': 0.0,
        'vsa_ppl': 0.0,
        'op_vsa_ppl': 0.0,
        'slot_vsa_ppl': 0.0,
        'op_margin': 0.0,
        'role_margin': 0.0,
        'op_acc': 0.0,
        'arg_acc': 0.0,
        'full_step_acc': 0.0,
        'vsa_reg_loss': 0.0,
        'val_head_loss': 0.0,
        'val_head_mean': 0.0,
    }
    total_n = 0
    use_amp = device.type == 'cuda'
    amp_ctx = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext

    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            b_idx = order[s:s + batch_size]
            batch = dataset.collate_batch(b_idx, const_bundles_gpu, device)
            bsz = len(b_idx)
            with amp_ctx():
                loss, m = model.supervised_loss_and_metrics(**batch)
            totals['loss'] += float(loss.item()) * bsz
            for k in m:
                totals[k] += m[k] * bsz
            total_n += bsz

    model.train()
    denom = max(1, total_n)
    return {'decisions': total_n, **{k: round(v / denom, 4) for k, v in totals.items()}}


def _load_fit_inputs(shards_dir, pref_shards_dir, pref_weight, enable_step_wm_refresh):
    """Check packed settings and preference coverage before initializing the training device."""
    pref_path = pref_shards_dir / 'manifest.json' if pref_shards_dir else None
    if pref_weight > 0 and (not pref_path or not pref_path.is_file()):
        raise ValueError('--pref-weight > 0 requires --pref-shards with a manifest.json')
    meta = json.loads((shards_dir / 'menu.json').read_text())
    if enable_step_wm_refresh or meta.get('enableStepWmRefresh'):
        raise ValueError('Step workingMemory refresh is unsupported on vsaLLM main')
    for path in (shards_dir / 'manifest.json', shards_dir / 'holdout/manifest.json', pref_path):
        if path is None or not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if manifest.get('enableStepWmRefresh'):
            raise ValueError(f'Step workingMemory refresh is unsupported on vsaLLM main: {path}')
        if path == pref_path and pref_weight > 0 and (not manifest.get('shards') or manifest.get('preferencesPacked') == 0):
            raise ValueError('--pref-weight > 0 requires nonempty preference shards')
    prefs = None
    if pref_path and pref_path.is_file():
        prefs = PreferenceShardDataset(pref_shards_dir, meta['menu'], meta.get('constCells', []))
        if pref_weight > 0 and len(prefs) == 0:
            raise ValueError('--pref-weight > 0 requires nonempty preference shards')
    return meta, prefs


def fit_from_shards(
    shards_dir: Path,
    out_zip: Path,
    epochs: int = 7,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    width: int = 192,
    layers: int = 4,
    ff_width: int = 768,
    word_embed_dim: int = 256,
    device_name: str = 'auto',
    seed: int = 731,
    max_steps: int = 0,
    soup_out: Path | None = None,
    best_out: Path | None = None,
    ckpt_dir: Path | None = None,
    clean_ckpts: bool = True,
    dump_val_preds_path: Path | None = None,
    arg_conditioning: str = 'none',
    contrastive_margin: float = 0.0,
    save_every_steps: int = 0,
    save_dir: Path | None = None,
    pref_shards_dir: Path | None = None,
    pref_weight: float = 0.0,
    pref_margin: float = 0.15,
    vsa_margin_weight: float = 0.0,
    enable_value_head: bool = False,
    enable_step_wm_refresh: bool | None = None,
):
    meta, pref_ds = _load_fit_inputs(shards_dir, pref_shards_dir, pref_weight, enable_step_wm_refresh)
    enforce_gpu_mem_fraction()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(
        'cuda' if (device_name == 'auto' and torch.cuda.is_available()) else ('cpu' if device_name == 'auto' else device_name)
    )
    use_cuda = device.type == 'cuda'
    amp_ctx = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if use_cuda else contextlib.nullcontext

    menu = meta['menu']
    wires = meta['wires']
    const_cells = meta.get('constCells', [])
    roles = [seed_of('r' + json.dumps([*w, 0], separators=(',', ':'))) for w in wires]
    vocab = json.loads((shards_dir / 'vocab.json').read_text())
    dim = int(menu['dim'])

    train_ds = BinaryShardDataset(shards_dir, menu, const_cells)
    holdout_dir = shards_dir / 'holdout'
    val_ds = (
        BinaryShardDataset(holdout_dir, menu, const_cells)
        if (holdout_dir / 'manifest.json').exists()
        else None
    )

    const_bundles_gpu = bundle_pairs_on_device(
        int(menu['constants']),
        torch.from_numpy(train_ds.const_pair_cell_idx).to(device),
        torch.from_numpy(train_ds.const_pair_seeds).to(device),
        torch.from_numpy(train_ds.const_pair_counts).to(device),
        dim,
    )

    model = VsaLlmPolicy(
        menu,
        roles,
        vocab_size=len(vocab),
        width=width,
        layers=layers,
        ff_width=ff_width,
        word_embed_dim=word_embed_dim,
        arg_conditioning=arg_conditioning,
        contrastive_margin=contrastive_margin,
        vsa_margin_weight=vsa_margin_weight,
        enable_value_head=enable_value_head,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    sft_rng = np.random.default_rng(seed)
    pref_rng = np.random.default_rng(seed + 1_000_003)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / batch_size))
    is_trial = 0 < max_steps <= 200
    effective_epochs = (
        1
        if is_trial
        else (max(epochs, math.ceil(max_steps / steps_per_epoch) + 1) if max_steps > 0 else epochs)
    )
    total_planned_steps = max_steps if max_steps > 0 else effective_epochs * steps_per_epoch
    warmup_steps = min(250, max(1, total_planned_steps // 10))

    active_ckpt_dir = ckpt_dir or (out_zip.parent / f'_ckpts_{out_zip.stem}')
    if not is_trial:
        active_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if save_dir is not None and not is_trial:
        save_dir.mkdir(parents=True, exist_ok=True)

    history_log = []
    trial_step_log = []
    step_exports = []
    global_step = 0
    best_val_acc = -1.0
    best_epoch = 0
    ckpt_paths: list[Path] = []
    t_start = time.monotonic()

    print(
        json.dumps({
            'event': 'fit_start',
            'device': str(device),
            'parameters': param_count,
            'vocabSize': len(vocab),
            'trainDecisions': len(train_ds),
            'holdoutDecisions': len(val_ds) if val_ds else 0,
            'epochs': effective_epochs,
            'batchSize': batch_size,
            'lr': lr,
            'maxSteps': max_steps,
            'argConditioning': arg_conditioning,
            'contrastiveMargin': contrastive_margin,
            'vsaMarginWeight': vsa_margin_weight,
            'enableValueHead': enable_value_head,
            'enableStepWmRefresh': False,
            'preferencePairs': len(pref_ds) if pref_ds is not None else 0,
            'prefWeight': pref_weight,
            'prefMargin': pref_margin,
            'saveEverySteps': save_every_steps,
            'saveDir': str(save_dir) if save_dir else None,
        }),
        flush=True,
    )

    for ep_num in range(1, effective_epochs + 1):
        if max_steps > 0 and global_step >= max_steps:
            break
        perm = sft_rng.permutation(len(train_ds))
        # Length-bucketed mini-batching (bucket width 16) to minimize padding waste & VRAM!
        perm = perm[np.argsort(train_ds.index[perm, 2] // 16, kind='stable')]
        batches = [perm[i:i + batch_size] for i in range(0, len(perm), batch_size)]
        sft_rng.shuffle(batches)
        if is_trial and ep_num == 1:
            # Put 10 longest mini-batches first in a trial so peak VRAM is tested immediately!
            by_cost = sorted(batches, key=lambda b: int(train_ds.index[b, 2].max()), reverse=True)
            batches = by_cost[:min(10, len(by_cost))] + batches[:max_steps]
        sft_order_sha1 = hashlib.sha1(np.concatenate(batches).astype(np.int32).tobytes()).hexdigest()[:12]

        totals = {
            'loss': 0.0,
            'vsa_ppl': 0.0,
            'op_vsa_ppl': 0.0,
            'slot_vsa_ppl': 0.0,
            'op_margin': 0.0,
            'role_margin': 0.0,
            'op_acc': 0.0,
            'arg_acc': 0.0,
            'full_step_acc': 0.0,
            'vsa_reg_loss': 0.0,
            'val_head_loss': 0.0,
            'val_head_mean': 0.0,
            'pref_loss': 0.0,
            'pref_acc': 0.0,
            'pref_gap': 0.0,
        }
        seen_n = 0
        seen_pref_n = 0
        pref_val_loss_sum = 0.0
        pref_batches = []
        pref_cursor = 0
        pref_stride = 1
        if pref_ds is not None and len(pref_ds) > 0 and (pref_weight > 0.0 or enable_value_head):
            pref_bsz = max(8, min(len(pref_ds), batch_size // 2))
            p_perm = pref_rng.permutation(len(pref_ds))
            p_perm = p_perm[np.argsort(pref_ds.index[p_perm, 2] // 16, kind='stable')]
            pref_batches = [p_perm[i:i + pref_bsz] for i in range(0, len(p_perm), pref_bsz)]
            pref_rng.shuffle(pref_batches)
            if is_trial and ep_num == 1:
                p_by_cost = sorted(pref_batches, key=lambda b: int(pref_ds.index[b, 2].max()), reverse=True)
                pref_batches = p_by_cost[:min(5, len(p_by_cost))] + pref_batches
            else:
                pref_stride = max(1, len(batches) // max(1, len(pref_batches)))

        for step_in_ep, b_idx in enumerate(batches):
            if max_steps > 0 and global_step >= max_steps:
                break

            # Warmup + cosine decay down to 0.05 * lr
            if global_step < warmup_steps:
                cur_lr = lr * (global_step + 1) / warmup_steps
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_planned_steps - warmup_steps))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr

            batch = train_ds.collate_batch(b_idx, const_bundles_gpu, device)
            bsz = len(b_idx)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                loss, m = model.supervised_loss_and_metrics(**batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {global_step + 1}: {loss.item()}')
            loss.backward()

            step_pref_loss_val = 0.0
            step_pref_acc_val = 0.0
            step_pref_gap_val = 0.0
            step_pref_val_loss = 0.0
            step_pref_n = 0
            # Run preference batches at most 1x per SFT epoch (never modulo-cycle 50x/epoch -> 380 epochs!).
            if pref_batches and (step_in_ep % pref_stride == 0) and (pref_cursor < len(pref_batches)):
                p_idx = pref_batches[pref_cursor]
                pref_cursor += 1
                step_pref_n = len(p_idx)
                p_batch = pref_ds.collate_batch(p_idx, const_bundles_gpu, device)
                with amp_ctx():
                    p_loss, p_vloss, pm = model.pairwise_preference_loss_and_metrics(
                        **p_batch,
                        margin=pref_margin,
                    )
                    aux_pref_total = pref_weight * p_loss + p_vloss
                if not torch.isfinite(aux_pref_total):
                    raise RuntimeError(f'Non-finite pref/val loss at step {global_step + 1}: {aux_pref_total.item()}')
                if aux_pref_total.requires_grad:
                    aux_pref_total.backward()
                step_pref_loss_val = pm['pref_loss']
                step_pref_acc_val = pm['pref_acc']
                step_pref_gap_val = pm['pref_gap']
                step_pref_val_loss = pm['pref_val_loss']

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1

            loss_val = float(loss.item())
            totals['loss'] += loss_val * bsz
            for k in m:
                totals[k] += m[k] * bsz
            if step_pref_n > 0:
                pref_val_loss_sum += step_pref_val_loss * step_pref_n
                totals['pref_loss'] += step_pref_loss_val * step_pref_n
                totals['pref_acc'] += step_pref_acc_val * step_pref_n
                totals['pref_gap'] += step_pref_gap_val * step_pref_n
                seen_pref_n += step_pref_n
            seen_n += bsz

            if is_trial:
                step_rec = {
                    'step': global_step,
                    'of': max_steps,
                    'loss': round(loss_val, 4),
                    **(
                        {
                            'pref_loss': round(step_pref_loss_val, 4),
                            'pref_acc': round(step_pref_acc_val, 4),
                        }
                        if pref_batches
                        else {}
                    ),
                    **(
                        {
                            'val_loss': round(m['val_head_loss'] + step_pref_val_loss, 4),
                            'val_mean': round(m['val_head_mean'], 4),
                        }
                        if enable_value_head
                        else {}
                    ),
                    'vsa_ppl': round(m['vsa_ppl'], 4),
                    'op_vsa_ppl': round(m['op_vsa_ppl'], 4),
                    'slot_vsa_ppl': round(m['slot_vsa_ppl'], 4),
                    'op_margin': round(m['op_margin'], 4),
                    'role_margin': round(m['role_margin'], 4),
                    'op_acc': round(m['op_acc'], 4),
                    'arg_acc': round(m['arg_acc'], 4),
                    'full_step_acc': round(m['full_step_acc'], 4),
                    'lr': round(cur_lr, 6),
                }
                trial_step_log.append(step_rec)
                print(json.dumps(step_rec), flush=True)
            elif global_step % 500 == 0:
                peak_gib = round(torch.cuda.max_memory_allocated() / (2 ** 30), 3) if use_cuda else 0.0
                print(
                    json.dumps({
                        'event': 'progress',
                        'epoch': ep_num,
                        'step': global_step,
                        'of': total_planned_steps,
                        'loss': round(totals['loss'] / max(1, seen_n), 4),
                        'full_step_acc': round(totals['full_step_acc'] / max(1, seen_n), 4),
                        'role_margin': round(totals['role_margin'] / max(1, seen_n), 4),
                        'vsa_ppl': round(totals['vsa_ppl'] / max(1, seen_n), 4),
                        'lr': round(cur_lr, 6),
                        'peakGiB': peak_gib,
                        'seconds': round(time.monotonic() - t_start, 1),
                    }),
                    flush=True,
                )

            if not is_trial and save_every_steps > 0 and save_dir is not None and global_step % save_every_steps == 0:
                step_zip = save_dir / f'step-{global_step:05d}.zip'
                exp_info = export_vsallm_archive(
                    model,
                    menu,
                    wires,
                    roles,
                    vocab,
                    step_zip,
                    untrained=False,
                    extra_manifest={'fitVariant': f'step-{global_step:05d}', 'step': global_step},
                )
                step_exports.append({'step': global_step, **exp_info})
                # Also save float32 `.pt` snapshot so the final-3 step checkpoints can be souped!
                ckpt_pt = active_ckpt_dir / f'step-{global_step:05d}.pt'
                with torch.no_grad():
                    proj_said = (model.word_pieces.weight.detach() @ model.meaning.weight.detach().T).cpu().float()
                    cpu_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                torch.save({'epoch': ep_num, 'step': global_step, 'state_dict': cpu_state, 'projected_said': proj_said, 'holdout_score': 0.0}, ckpt_pt)
                ckpt_paths.append(ckpt_pt)
                print(json.dumps({'event': 'step_checkpoint_saved', 'step': global_step, **exp_info}), flush=True)

        denom = max(1, seen_n)
        pref_denom = max(1, seen_pref_n)
        peak_gib = round(torch.cuda.max_memory_allocated() / (2 ** 30), 3) if use_cuda else 0.0
        ep_row = {
            'epoch': ep_num,
            'step': global_step,
            'decisions': seen_n,
            'prefPairsSeen': seen_pref_n,
            'sftOrderSha1': sft_order_sha1,
            'seconds': round(time.monotonic() - t_start, 1),
            'peakGiB': peak_gib,
            **{
                k: round(v / (pref_denom if k in ('pref_loss', 'pref_acc', 'pref_gap') else denom), 4)
                for k, v in totals.items()
            },
            'pref_val_head_loss': round(pref_val_loss_sum / pref_denom, 4),
        }

        if val_ds is not None and not is_trial:
            val_metrics = evaluate_dataset(model, val_ds, const_bundles_gpu, batch_size, device)
            ep_row['holdout'] = val_metrics
            score = val_metrics['full_step_acc']
        else:
            score = ep_row['full_step_acc']

        history_log.append(ep_row)
        print(json.dumps(ep_row), flush=True)

        if is_trial and global_step >= max_steps:
            break

        # Save epoch checkpoint in `runs/` when step-based checkpointing is disabled
        with torch.no_grad():
            proj_said = (model.word_pieces.weight.detach() @ model.meaning.weight.detach().T).cpu().float()
            cpu_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        if save_every_steps <= 0 or save_dir is None:
            ckpt_file = active_ckpt_dir / f'epoch-{ep_num}.pt'
            torch.save({'epoch': ep_num, 'step': global_step, 'state_dict': cpu_state, 'projected_said': proj_said, 'holdout_score': score}, ckpt_file)
            ckpt_paths.append(ckpt_file)

        if score > best_val_acc:
            best_val_acc = score
            best_epoch = ep_num
            if best_out is not None:
                export_vsallm_archive(
                    None,
                    menu,
                    wires,
                    roles,
                    vocab,
                    best_out,
                    custom_state_np={k: v.numpy() for k, v in cpu_state.items()},
                    custom_projected_said_np=proj_said.numpy(),
                    width_override=width,
                    extra_manifest={'fitVariant': f'best-epoch-{ep_num}', 'argConditioning': arg_conditioning},
                )

        if max_steps > 0 and global_step >= max_steps:
            break

    # Export final epoch archive (`out_zip`) unless this is a trial-only run that passes `--no-write`
    exported_final = export_vsallm_archive(
        model,
        menu,
        wires,
        roles,
        vocab,
        out_zip,
        untrained=False,
        extra_manifest={'fitVariant': f'final-step-{global_step}', 'step': global_step},
    )

    soup_report = None
    if not is_trial and len(ckpt_paths) >= 3 and (soup_out is not None or val_ds is not None):
        last3 = ckpt_paths[-3:]
        loaded = [torch.load(p, map_location='cpu', weights_only=True) for p in last3]
        avg_state_np = {}
        for k in loaded[0]['state_dict']:
            avg_state_np[k] = (sum(d['state_dict'][k] for d in loaded) / len(loaded)).numpy()
        avg_said_np = (sum(d['projected_said'] for d in loaded) / len(loaded)).numpy()

        # Evaluate float32 soup on sealed holdout!
        soup_holdout = None
        if val_ds is not None:
            soup_model = VsaLlmPolicy(
                menu,
                roles,
                vocab_size=len(vocab),
                width=width,
                layers=layers,
                ff_width=ff_width,
                word_embed_dim=word_embed_dim,
                arg_conditioning=arg_conditioning,
                contrastive_margin=contrastive_margin,
                vsa_margin_weight=vsa_margin_weight,
                enable_value_head=enable_value_head,
            ).to(device)
            soup_sd = {k: torch.from_numpy(v) for k, v in avg_state_np.items()}
            soup_model.load_state_dict(soup_sd, strict=True)
            # Install exact averaged `said` into `soup_model` via identity projection for exact holdout evaluation
            with torch.no_grad():
                soup_model.word_pieces = nn.Embedding.from_pretrained(
                    torch.from_numpy(avg_said_np).to(device), freeze=True
                )
                soup_model.meaning = nn.Linear(width, width, bias=False).to(device)
                nn.init.eye_(soup_model.meaning.weight)
            soup_holdout = evaluate_dataset(soup_model, val_ds, const_bundles_gpu, batch_size, device)

        target_soup_path = soup_out or out_zip.with_name(f'{out_zip.stem}-soup.zip')
        soup_tags = [d.get('step', d['epoch']) for d in loaded]
        exported_soup = export_vsallm_archive(
            None,
            menu,
            wires,
            roles,
            vocab,
            target_soup_path,
            custom_state_np=avg_state_np,
            custom_projected_said_np=avg_said_np,
            width_override=width,
            extra_manifest={'fitVariant': f'soup-{soup_tags}', 'argConditioning': arg_conditioning},
        )
        soup_report = {
            'checkpointsAveraged': soup_tags,
            'holdout': soup_holdout,
            'exported': exported_soup,
        }
        print(json.dumps({'event': 'soup_evaluated', **soup_report}), flush=True)

    if clean_ckpts and active_ckpt_dir.exists():
        for p in ckpt_paths:
            p.unlink(missing_ok=True)
        try:
            active_ckpt_dir.rmdir()
        except OSError:
            pass

    # Optional numerical parity prediction dump on sealed validation (`--dump-val-preds`)!
    if dump_val_preds_path is not None and val_ds is not None:
        dump_validation_predictions_for_parity(
            prequant_model=model,
            archive_path=out_zip,
            menu=menu,
            roles=roles,
            val_ds=val_ds,
            const_bundles_gpu=const_bundles_gpu,
            batch_size=batch_size,
            device=device,
            out_json_path=dump_val_preds_path,
        )

    peak_gib = round(torch.cuda.max_memory_allocated() / (2 ** 30), 3) if use_cuda else 0.0
    return {
        'device': str(device),
        'parameters': param_count,
        'argConditioning': arg_conditioning,
        'contrastiveMargin': contrastive_margin,
        'vsaMarginWeight': vsa_margin_weight,
        'enableValueHead': enable_value_head,
        'enableStepWmRefresh': False,
        'preferencePairs': len(pref_ds) if pref_ds is not None else 0,
        'prefWeight': pref_weight,
        'prefMargin': pref_margin,
        'vocabSize': len(vocab),
        'decisions': len(train_ds),
        'holdoutDecisions': len(val_ds) if val_ds else 0,
        'bestEpoch': best_epoch,
        'bestHoldoutFullStepAcc': round(best_val_acc, 4) if best_val_acc >= 0 else None,
        'peakGiB': peak_gib,
        'wallSeconds': round(time.monotonic() - t_start, 2),
        'trialSteps': trial_step_log if is_trial else None,
        'stepExports': step_exports or None,
        'epochs': history_log,
        'exported': exported_final,
        'soup': soup_report,
    }


def load_dequantized_archive_model(
    archive_path: Path,
    menu: dict,
    roles: list[int],
    device: torch.device,
) -> VsaLlmPolicy:
    """Load an exported `.zip` archive back into float32 PyTorch (`q * scale`) for exact JS-vs-Python numerical parity check."""
    with zipfile.ZipFile(archive_path, 'r') as zf:
        manifest = json.loads(zf.read('manifest.json').decode('utf-8'))
        weights_bytes = zf.read('weights')
        said_bytes = zf.read('said')
        vocab = json.loads(zf.read('vocab.json').decode('utf-8'))

    width = int(manifest['said']['width'])
    pieces_cnt = int(manifest['said']['pieces'])
    tensors_meta = manifest['tensors']
    layers = sum(1 for k in tensors_meta if k.endswith('.attn.weight'))
    ff_width = int(tensors_meta['write.0.weight']['shape'][0])
    arg_conditioning = manifest.get(
        'argConditioning',
        'successive' if 'arg_step.0.weight' in tensors_meta else 'none',
    )
    has_value_head = 'value_head.weight' in tensors_meta

    mod = VsaLlmPolicy(
        menu,
        roles,
        vocab_size=pieces_cnt,
        width=width,
        layers=layers,
        ff_width=ff_width,
        word_embed_dim=width,
        arg_conditioning=arg_conditioning,
        enable_value_head=has_value_head,
    ).to(device)

    sd = mod.state_dict()
    for key, info in tensors_meta.items():
        offset = int(info['offset'])
        shape = info['shape']
        if len(shape) == 1:
            n = int(shape[0])
            arr = np.frombuffer(weights_bytes, dtype='<f4', count=n, offset=offset).copy()
        else:
            n, d = int(shape[0]), int(shape[1])
            scales = np.frombuffer(weights_bytes, dtype='<f4', count=n, offset=offset)
            q = np.frombuffer(weights_bytes, dtype='i1', count=n * d, offset=offset + 4 * n).reshape(n, d)
            arr = (q.astype(np.float32) * scales[:, None]).copy()
        sd[key] = torch.from_numpy(arr).to(device)

    w_scales = np.frombuffer(said_bytes, dtype='<f4', count=pieces_cnt, offset=0)
    w_q = np.frombuffer(said_bytes, dtype='i1', count=pieces_cnt * width, offset=4 * pieces_cnt).reshape(pieces_cnt, width)
    said_f32 = (w_q.astype(np.float32) * w_scales[:, None]).copy()

    mod.load_state_dict(sd, strict=True)
    with torch.no_grad():
        mod.word_pieces = nn.Embedding.from_pretrained(torch.from_numpy(said_f32).to(device), freeze=True)
        mod.meaning = nn.Linear(width, width, bias=False).to(device)
        nn.init.eye_(mod.meaning.weight)
    mod.eval()
    return mod


def predict_dataset_decisions_f32(
    model: VsaLlmPolicy,
    dataset: BinaryShardDataset,
    const_bundles_gpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> list[dict]:
    """Predict `[pred_op, pred_args_in_original_circuit_coords]` in pure float32 (no teacher forcing, no bfloat16)
    for every decision `0 .. len(dataset) - 1` in canonical shard/decision order."""
    model.eval()
    n_const = dataset.n_const
    out = []
    indices_all = np.arange(len(dataset), dtype=np.int64)

    with torch.no_grad():
        for s in range(0, len(indices_all), batch_size):
            b_idx = indices_all[s:s + batch_size]
            batch = dataset.collate_batch(b_idx, const_bundles_gpu, device)
            # Reconstruct snapshot -> original circuit coordinate map per sample
            new_to_old_list = []
            meta_list = []
            for idx in b_idx:
                s_idx, d_i, _ = dataset.index[idx]
                sh = dataset.shards[int(s_idx)]
                dec = sh['decisions'][int(d_i)]
                ep_i = int(dec[0])
                step_pos = int(dec[1])
                c0_o = int(sh['ep_order_starts'][ep_i])
                c1_o = int(sh['ep_order_starts'][ep_i + 1])
                ep_order = sh['dep_orders'][c0_o:c1_o]
                active_local = ep_order[ep_order <= step_pos]
                new_to_old = list(range(n_const)) + [n_const + int(lc) for lc in active_local]
                new_to_old_list.append(new_to_old)
                meta_list.append((int(s_idx), int(ep_i), int(step_pos)))

            _, _, tool_cos, role_cos_masked, allowed, val_logit = model.forward_sequence(
                batch['wire_bundles'],
                batch['piece_ids'],
                batch['piece_mask'],
                batch['decision_steps'],
                batch['wire_types'],
                target_ops=None,
                edge_src=batch['edge_src'],
                edge_dst=batch['edge_dst'],
                edge_role=batch['edge_role'],
                valid_cell_mask=batch['valid_cell_mask'],
                return_value=True,
            )
            pred_ops = tool_cos.argmax(dim=-1).cpu().numpy()
            pred_args = role_cos_masked.argmax(dim=-1).cpu().numpy()
            has_allowed = allowed.any(dim=-1).cpu().numpy()
            max_op_cos = tool_cos.max(dim=-1).values.cpu().numpy()
            val_probs = torch.sigmoid(val_logit).cpu().numpy() if val_logit is not None else None

            for bi in range(len(b_idx)):
                op = int(pred_ops[bi])
                n_slots = model.slot_counts[op]
                n2o = new_to_old_list[bi]
                args_orig = []
                for si in range(n_slots):
                    if not has_allowed[bi, si]:
                        if not model.slot_is_optional[op][si]:
                            args_orig = []
                            break
                        args_orig.append(-1)
                    else:
                        snap_pos = int(pred_args[bi, si])
                        args_orig.append(int(n2o[snap_pos]) if 0 <= snap_pos < len(n2o) else -1)
                s_idx, ep_i, step_pos = meta_list[bi]
                rec_out = {
                    'shard': s_idx,
                    'ep': ep_i,
                    'stepPos': step_pos,
                    'op': op,
                    'args': args_orig,
                    'opCos': round(float(max_op_cos[bi]), 6),
                }
                if val_probs is not None:
                    rec_out['value'] = round(float(val_probs[bi]), 6)
                out.append(rec_out)
    return out


def dump_validation_predictions_for_parity(
    prequant_model: VsaLlmPolicy | None,
    archive_path: Path,
    menu: dict,
    roles: list[int],
    val_ds: BinaryShardDataset,
    const_bundles_gpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
    out_json_path: Path,
) -> dict:
    archive_f32_model = load_dequantized_archive_model(archive_path, menu, roles, device)
    archive_preds = predict_dataset_decisions_f32(archive_f32_model, val_ds, const_bundles_gpu, batch_size, device)
    prequant_preds = (
        predict_dataset_decisions_f32(prequant_model, val_ds, const_bundles_gpu, batch_size, device)
        if prequant_model is not None
        else None
    )

    py_int8_vs_f32_agree = None
    if prequant_preds is not None:
        matches = sum(
            1 for a, b in zip(prequant_preds, archive_preds)
            if a['op'] == b['op'] and a['args'] == b['args']
        )
        py_int8_vs_f32_agree = round(matches / max(1, len(archive_preds)), 6)

    payload = {
        'archive': str(archive_path),
        'decisions': len(archive_preds),
        'pyPreQuantVsDequantArchiveAgreement': py_int8_vs_f32_agree,
        'archiveFloat32Preds': archive_preds,
        'preQuantFloat32Preds': prequant_preds,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(payload) + '\n')
    return {'decisions': len(archive_preds), 'pyPreQuantVsDequantArchiveAgreement': py_int8_vs_f32_agree}


def run_cpu_smoke_check(
    menu_json_path: Path,
    out_zip: Path,
    arg_conditioning: str = 'none',
    contrastive_margin: float = 0.0,
):
    """Fast <3s CPU verification of forward pass, graph messages, supervised + preference loss, metrics, and export."""
    torch.manual_seed(20261229)
    meta = json.loads(menu_json_path.read_text())
    menu = meta['menu']
    wires = meta['wires']
    roles = [seed_of('r' + json.dumps([*w, 0], separators=(',', ':'))) for w in wires]
    vocab = ['[PAD]', '[UNK]', 'riga', 'oslo', 'nights', 'longer', 'backwards', 'yes', 'happier', 'hello', 'two', 'five']

    model = VsaLlmPolicy(
        menu,
        roles,
        vocab_size=len(vocab),
        width=192,
        layers=2,
        ff_width=384,
        word_embed_dim=64,
        arg_conditioning=arg_conditioning,
        contrastive_margin=contrastive_margin,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    bsz = 4
    seq_after_const = 6
    total_n = menu['constants'] + seq_after_const
    bundles = torch.randn(bsz, total_n, menu['dim']) * 0.1
    piece_ids = torch.randint(0, len(vocab), (bsz, total_n, 3))
    piece_mask = torch.zeros(bsz, total_n, 3)
    piece_mask[:, menu['constants']:, 0] = 1.0
    steps = torch.full((bsz,), seq_after_const - 1, dtype=torch.long)
    types = torch.zeros(bsz, total_n, dtype=torch.long)
    for idx, pub in enumerate(menu['public']):
        t_idx = menu['classes'].index(pub['type']) if pub['type'] in menu['classes'] else 0
        types[:, idx] = max(0, t_idx)
    val_type = menu['classes'].index('vm.value')
    types[:, menu['constants']:-1] = val_type
    edge_src = torch.tensor([menu['constants']], dtype=torch.long)
    edge_dst = torch.tensor([0], dtype=torch.long)
    edge_role = torch.tensor([1], dtype=torch.long)

    gold_ops = torch.tensor([0, 1, 11, 0], dtype=torch.long)
    arity = max(len(s) for s in menu['slots'])
    gold_args = torch.full((bsz, arity), -1, dtype=torch.long)
    # Test non-STOP argument conditioning + contrastive margin on bsz[1] (session-remember) & bsz[2] (reason-calc)
    gold_args[1, 0] = 0  # party.user
    gold_args[1, 1] = 3  # field.*
    gold_args[1, 2] = menu['constants']  # spoken vm.value
    gold_args[1, 3] = 2  # arg.none
    gold_args[1, 4] = 2  # arg.none
    calcop_idx = next(i for i, p in enumerate(menu['public']) if p['type'] == 'reason.calc.op')
    gold_args[2, 0] = calcop_idx
    gold_args[2, 1] = menu['constants']
    gold_args[2, 2] = menu['constants'] + 1

    metrics_log = []
    for _ in range(3):
        opt.zero_grad()
        sup_loss, metrics = model.supervised_loss_and_metrics(
            bundles, piece_ids, piece_mask, steps, types, gold_ops, gold_args,
            edge_src=edge_src, edge_dst=edge_dst, edge_role=edge_role,
        )
        pref_loss = model.preference_margin_loss(
            bundles, piece_ids, piece_mask, steps, types,
            preferred_ops=torch.zeros(bsz, dtype=torch.long),
            rejected_ops=torch.ones(bsz, dtype=torch.long),
        )
        (sup_loss + 0.2 * pref_loss).backward()
        opt.step()
        metrics_log.append({'loss': round(float(sup_loss.item()), 4), **metrics})

    exported = export_vsallm_archive(model, menu, wires, roles, vocab, out_zip, untrained=False)
    return {'steps': metrics_log, 'exported': exported}


def build_vocab_from_episodes(episodes: list[dict], max_vocab: int = 16384) -> list[str]:
    from collections import Counter
    import unicodedata
    counts: Counter[str] = Counter()
    for ep in episodes:
        for cell in ep.get('packed', {}).get('cells', []):
            txt = cell.get('text', '')
            if not txt:
                continue
            plain = ''.join(
                ch for ch in unicodedata.normalize('NFD', txt.lower())
                if unicodedata.category(ch) != 'Mn'
            )
            for tok in plain.split():
                clean = tok.strip('.,;:!?()[]{}"\'')
                if clean:
                    counts[clean] += 1
                if tok:
                    counts[tok] += 1
    vocab = ['[PAD]', '[UNK]']
    for ch in 'abcdefghijklmnopqrstuvwxyz0123456789-_/.:,?!\'"+=()[]@#%&*':
        vocab.append(ch)
        vocab.append('##' + ch)
    seen = set(vocab)
    for w, _ in counts.most_common(max_vocab):
        if w not in seen and len(vocab) < max_vocab:
            seen.add(w)
            vocab.append(w)
    return vocab


def wordpiece_ids_for_text(text: str, vocab_map: dict[str, int], max_pieces: int = 16) -> tuple[list[int], list[float]]:
    import re
    import unicodedata
    if not text:
        return [0] * max_pieces, [0.0] * max_pieces
    words = [w for w in text.split() if w]
    if not words:
        return [0] * max_pieces, [0.0] * max_pieces
    unk = vocab_map.get('[UNK]', 1)
    ids: list[int] = []
    weights: list[float] = []
    for word in words:
        plain = ''.join(
            ch for ch in unicodedata.normalize('NFD', word.lower())
            if unicodedata.category(ch) != 'Mn'
        )
        runs = re.findall(r'[^\s\w]|_|[a-z0-9]+', plain)
        cut: list[int] = []
        for run in runs:
            chars = list(run)
            i = 0
            sub: list[int] = []
            while i < len(chars):
                j = len(chars)
                found_id = None
                while j > i:
                    cand = ('##' if i > 0 else '') + ''.join(chars[i:j])
                    if cand in vocab_map:
                        found_id = vocab_map[cand]
                        break
                    j -= 1
                if found_id is None:
                    sub = [unk]
                    break
                sub.append(found_id)
                i = j
            cut.extend(sub)
        if not cut:
            continue
        share = 1.0 / (len(cut) * len(words))
        for pid in cut:
            if len(ids) < max_pieces:
                ids.append(pid)
                weights.append(share)
    pad = max_pieces - len(ids)
    return ids + [0] * pad, weights + [0.0] * pad


def fit_episodes(
    menu_json_path: Path,
    episodes_path: Path,
    out_zip: Path,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    width: int = 192,
    layers: int = 4,
    ff_width: int = 768,
    device_name: str = 'auto',
    seed: int = 731,
):
    """JSONL episode trainer (for small fixture tests) sharing the exact on-device bundling & graph message forward pass."""
    enforce_gpu_mem_fraction()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if (device_name == 'auto' and torch.cuda.is_available()) else ('cpu' if device_name == 'auto' else device_name))

    meta = json.loads(menu_json_path.read_text())
    menu = meta['menu']
    wires = meta['wires']
    const_cells = meta.get('constCells', [])
    dim = int(menu['dim'])
    n_const = int(menu['constants'])
    arity = max(len(s) for s in menu['slots'])
    roles = [seed_of('r' + json.dumps([*w, 0], separators=(',', ':'))) for w in wires]

    episodes = [json.loads(line) for line in episodes_path.open() if line.strip()]
    assert episodes, f'No episodes found in {episodes_path}'
    vocab = build_vocab_from_episodes(episodes)
    vocab_map = {w: i for i, w in enumerate(vocab)}

    c_p_cells, c_p_seeds = [], []
    c_p_cnt = np.zeros(n_const, dtype=np.float32)
    c_edges = []
    for ci in range(n_const):
        cell = const_cells[ci] if ci < len(const_cells) else {'pairs': [], 'edges': []}
        ps = cell.get('pairs', [])
        c_p_cnt[ci] = len(ps)
        for r, v in ps:
            c_p_cells.append(ci)
            c_p_seeds.append((int(r) & 0xFFFFFFFF, int(v) & 0xFFFFFFFF))
        for to, r_idx in cell.get('edges', []):
            c_edges.append((ci, int(to), int(r_idx)))

    const_bundles_gpu = bundle_pairs_on_device(
        n_const,
        torch.tensor(c_p_cells, dtype=torch.int64, device=device),
        torch.tensor(c_p_seeds, dtype=torch.int64, device=device) if c_p_seeds else torch.zeros((0, 2), dtype=torch.int64, device=device),
        torch.from_numpy(c_p_cnt).to(device),
        dim,
    )
    const_types = np.array(
        [max(0, menu['classes'].index(pub['type'])) if pub['type'] in menu['classes'] else 0 for pub in menu['public']],
        dtype=np.int64,
    )

    max_pieces = 16
    samples = []
    for ep in episodes:
        cells = ep['packed']['cells']
        order = ep['packed'].get('order') or [ci for ci, c in enumerate(cells) if not c['gone']]
        ep_types = np.asarray(ep['types'], dtype=np.int64)
        for dec in ep['decisions']:
            t = dec['target']
            step_pos = int(t[0])
            active_seq = [ci for ci in order if ci <= step_pos]
            old_to_new = np.full(n_const + step_pos + 1, -1, dtype=np.int32)
            old_to_new[:n_const] = np.arange(n_const, dtype=np.int32)
            for k, loc_c in enumerate(active_seq):
                old_to_new[n_const + loc_c] = n_const + k
            remapped_args = [int(old_to_new[a]) if a >= 0 else -1 for a in t[2:2 + arity]]
            samples.append((cells, ep_types, active_seq, old_to_new, int(t[1]), remapped_args))

    model = VsaLlmPolicy(menu, roles, vocab_size=len(vocab), width=width, layers=layers, ff_width=ff_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * math.ceil(len(samples) / batch_size))
    )
    rng = np.random.default_rng(seed)
    history_log = []

    for ep_num in range(1, epochs + 1):
        order_idx = rng.permutation(len(samples))
        tot_loss, tot_ppl, tot_margin, tot_rmargin, tot_acc, tot_aacc, tot_facc, n_b = (0.0,) * 7 + (0,)
        for s_i in range(0, len(order_idx), batch_size):
            batch_rows = [samples[k] for k in order_idx[s_i:s_i + batch_size]]
            bsz = len(batch_rows)
            max_seq = max(len(r[2]) for r in batch_rows)
            width_n = n_const + max_seq

            b_pids = np.zeros((bsz, width_n, max_pieces), dtype=np.int64)
            b_pwts = np.zeros((bsz, width_n, max_pieces), dtype=np.float32)
            b_types = np.zeros((bsz, width_n), dtype=np.int64)
            b_types[:, :n_const] = const_types[None, :]
            b_valid = np.zeros((bsz, width_n), dtype=bool)
            b_valid[:, :n_const] = True
            b_steps = np.zeros(bsz, dtype=np.int64)
            b_ops = np.zeros(bsz, dtype=np.int64)
            b_args = np.full((bsz, arity), -1, dtype=np.int64)

            p_cells, p_seeds, p_cnts, cell_pos = [], [], [], []
            e_src, e_dst, e_role = [], [], []
            flat_c = 0

            for bi, (cells, ep_types, active_seq, old_to_new, gop, gargs) in enumerate(batch_rows):
                m_seq = len(active_seq)
                b_steps[bi] = m_seq - 1
                b_ops[bi] = gop
                b_args[bi, :len(gargs)] = gargs
                b_valid[bi, n_const:n_const + m_seq] = True
                base_flat = bi * width_n
                for ce_u, ce_v, ce_r in c_edges:
                    e_src.append(base_flat + ce_u)
                    e_dst.append(base_flat + ce_v)
                    e_role.append(ce_r)
                for k, loc_c in enumerate(active_seq):
                    c = cells[loc_c]
                    b_types[bi, n_const + k] = ep_types[n_const + loc_c]
                    if c.get('text'):
                        ids_c, wts_c = wordpiece_ids_for_text(c['text'], vocab_map, max_pieces)
                        b_pids[bi, n_const + k] = ids_c
                        b_pwts[bi, n_const + k] = wts_c
                    ps = c.get('pairs', [])
                    p_cnts.append(len(ps))
                    cell_pos.append((bi, n_const + k))
                    for r, v in ps:
                        p_cells.append(flat_c)
                        p_seeds.append((int(r) & 0xFFFFFFFF, int(v) & 0xFFFFFFFF))
                    for to, r_idx in c.get('edges', []):
                        if to < len(old_to_new) and old_to_new[to] >= 0:
                            e_src.append(base_flat + n_const + k)
                            e_dst.append(base_flat + int(old_to_new[to]))
                            e_role.append(int(r_idx))
                    flat_c += 1

            seq_bundles = bundle_pairs_on_device(
                flat_c,
                torch.tensor(p_cells, dtype=torch.int64, device=device),
                torch.tensor(p_seeds, dtype=torch.int64, device=device) if p_seeds else torch.zeros((0, 2), dtype=torch.int64, device=device),
                torch.tensor(p_cnts, dtype=torch.float32, device=device),
                dim,
            )
            wire_bundles = torch.zeros((bsz, width_n, dim), dtype=torch.float32, device=device)
            wire_bundles[:, :n_const] = const_bundles_gpu[None, :, :]
            cp_t = torch.tensor(cell_pos, dtype=torch.int64, device=device)
            wire_bundles[cp_t[:, 0], cp_t[:, 1]] = seq_bundles

            optimizer.zero_grad()
            loss, metrics = model.supervised_loss_and_metrics(
                wire_bundles,
                torch.from_numpy(b_pids).to(device),
                torch.from_numpy(b_pwts).to(device),
                torch.from_numpy(b_steps).to(device),
                torch.from_numpy(b_types).to(device),
                torch.from_numpy(b_ops).to(device),
                torch.from_numpy(b_args).to(device),
                edge_src=torch.tensor(e_src, dtype=torch.int64, device=device),
                edge_dst=torch.tensor(e_dst, dtype=torch.int64, device=device),
                edge_role=torch.tensor(e_role, dtype=torch.int64, device=device),
                valid_cell_mask=torch.from_numpy(b_valid).to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tot_loss += float(loss.item())
            tot_ppl += metrics['vsa_ppl']
            tot_margin += metrics['op_margin']
            tot_rmargin += metrics['role_margin']
            tot_acc += metrics['op_acc']
            tot_aacc += metrics['arg_acc']
            tot_facc += metrics['full_step_acc']
            n_b += 1

        row_log = {
            'epoch': ep_num,
            'decisions': len(samples),
            'loss': round(tot_loss / max(1, n_b), 4),
            'vsa_ppl': round(tot_ppl / max(1, n_b), 4),
            'op_margin': round(tot_margin / max(1, n_b), 4),
            'role_margin': round(tot_rmargin / max(1, n_b), 4),
            'op_acc': round(tot_acc / max(1, n_b), 4),
            'arg_acc': round(tot_aacc / max(1, n_b), 4),
            'full_step_acc': round(tot_facc / max(1, n_b), 4),
        }
        history_log.append(row_log)
        print(json.dumps(row_log), flush=True)

    exported = export_vsallm_archive(model, menu, wires, roles, vocab, out_zip, untrained=False)
    return {'device': str(device), 'vocabSize': len(vocab), 'decisions': len(samples), 'epochs': history_log, 'exported': exported}


def main():
    parser = argparse.ArgumentParser(description='Standalone PyTorch trainer for vsaLLM')
    parser.add_argument('--menu-json', type=Path, default=None, help='Path to compiled menu.json')
    parser.add_argument('--shards-dir', type=Path, default=None, help='Path to binary shard directory from replay-and-pack.mjs')
    parser.add_argument('--episodes', type=Path, default=None, help='Path to packed episodes.jsonl (small fixture tests)')
    parser.add_argument('--out', type=Path, default=None, help='Output .zip archive path')
    parser.add_argument('--soup-out', type=Path, default=None, help='Optional output .zip path for final-3-epoch uniform soup')
    parser.add_argument('--best-out', type=Path, default=None, help='Optional output .zip path for best holdout epoch')
    parser.add_argument('--ckpt-dir', type=Path, default=None, help='Temporary epoch checkpoint folder inside runs/')
    parser.add_argument('--keep-ckpts', action='store_true', help='Keep intermediate .pt checkpoints after souping')
    parser.add_argument('--epochs', type=int, default=7)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1.2e-3)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--ff-width', type=int, default=768)
    parser.add_argument('--word-embed-dim', type=int, default=256)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--max-steps', type=int, default=0, help='Cap steps (e.g. 30 for a GPU trial, 32000 for matched A/B)')
    parser.add_argument('--arg-conditioning', type=str, default='none', choices=['none', 'successive'], help='Variant 1 (none) vs Variant 2 (successive)')
    parser.add_argument('--contrastive-margin', type=float, default=0.0, help='Slot candidate cosine contrastive margin (e.g. 0.15)')
    parser.add_argument('--pref-shards', type=Path, default=None, help='Optional pairwise preference shard folder (e.g. runs/pack-runc/prefs)')
    parser.add_argument('--pref-weight', type=float, default=0.0, help='Weight on pairwise preference margin-ranking loss (e.g. 0.35)')
    parser.add_argument('--pref-margin', type=float, default=0.15, help='Cosine margin for pairwise preference loss')
    parser.add_argument('--vsa-margin-weight', type=float, default=0.0, help='Weight on geometric VSA resonance-margin / cleanup entropy regularizer')
    parser.add_argument('--enable-value-head', nargs='?', const='true', default='false', help='Enable optional diagnostic scalar value_head (true/false)')
    parser.add_argument('--enable-step-wm-refresh', type=str, default='auto', choices=['auto', 'false'], help='Step workingMemory refresh is unsupported on main')
    parser.add_argument('--save-every-steps', type=int, default=0, help='Export intermediate .zip archive every N steps')
    parser.add_argument('--save-dir', type=Path, default=None, help='Directory for intermediate step checkpoints')
    parser.add_argument('--dump-val-preds', type=Path, default=None, help='Dump float32 & archive validation predictions JSON for JS parity check')
    parser.add_argument('--eval-archive-only', type=Path, default=None, help='Evaluate an existing .zip archive on --shards-dir/holdout and dump predictions')
    parser.add_argument('--smoke-cpu', action='store_true', help='Run fast <3s CPU verification check')
    args = parser.parse_args()
    if args.pref_weight > 0 and (args.shards_dir is None or args.smoke_cpu or args.eval_archive_only is not None):
        parser.error('--pref-weight > 0 requires a fit with --shards-dir and --pref-shards')

    if args.eval_archive_only is not None:
        assert args.shards_dir is not None and args.dump_val_preds is not None, '--eval-archive-only requires --shards-dir and --dump-val-preds'
        enforce_gpu_mem_fraction()
        device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device))
        meta = json.loads((args.shards_dir / 'menu.json').read_text())
        menu = meta['menu']
        wires = meta['wires']
        const_cells = meta.get('constCells', [])
        with zipfile.ZipFile(args.eval_archive_only, 'r') as zf:
            arch_man = json.loads(zf.read('manifest.json'))
        arch_wires = arch_man.get('wires') or wires
        roles = [seed_of('r' + json.dumps([*w, 0], separators=(',', ':'))) for w in arch_wires]
        val_ds = BinaryShardDataset(args.shards_dir / 'holdout', menu, const_cells)
        if arch_wires != wires:
            arch_idx_map = {tuple(w): i + 1 for i, w in enumerate(arch_wires)}
            lut = np.zeros(len(wires) + 1, dtype=np.int64)
            for i, w in enumerate(wires):
                lut[i + 1] = arch_idx_map.get(tuple(w), 0)
            if len(val_ds.const_edges) > 0:
                ce = val_ds.const_edges.copy()
                ce[:, 2] = lut[ce[:, 2]]
                val_ds.const_edges = ce
            for sh in val_ds.shards:
                se = sh['edges'].copy()
                se[:, 1] = lut[se[:, 1]].astype(se.dtype)
                sh['edges'] = se
        const_bundles_gpu = bundle_pairs_on_device(
            int(menu['constants']),
            torch.from_numpy(val_ds.const_pair_cell_idx).to(device),
            torch.from_numpy(val_ds.const_pair_seeds).to(device),
            torch.from_numpy(val_ds.const_pair_counts).to(device),
            int(menu['dim']),
        )
        rep = dump_validation_predictions_for_parity(
            prequant_model=None,
            archive_path=args.eval_archive_only,
            menu=menu,
            roles=roles,
            val_ds=val_ds,
            const_bundles_gpu=const_bundles_gpu,
            batch_size=args.batch_size,
            device=device,
            out_json_path=args.dump_val_preds,
        )
        print(json.dumps(rep, indent=2), flush=True)
        return

    if args.smoke_cpu:
        if args.menu_json is not None and args.out is not None:
            res = run_cpu_smoke_check(
                args.menu_json,
                args.out,
                arg_conditioning=args.arg_conditioning,
                contrastive_margin=args.contrastive_margin,
            )
            print(json.dumps(res, indent=2))
            return
        import subprocess
        import tempfile
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory(prefix='vsallm-smoke-') as tmpd:
            tmp_path = Path(tmpd)
            menu_path = args.menu_json if args.menu_json is not None else (tmp_path / 'menu.json')
            if args.menu_json is None:
                subprocess.run(
                    [
                        'node',
                        '-e',
                        f'import {{writeFileSync}} from "node:fs"; import {{compileVsaLlmMenu}} from "./src/tools/menu.mjs"; import {{buildWireKeyList}} from "./src/vsa/network.mjs"; const c = await compileVsaLlmMenu(); writeFileSync({json.dumps(str(menu_path))}, JSON.stringify({{menu: c, wires: buildWireKeyList(c)}}));',
                    ],
                    cwd=str(repo_root),
                    check=True,
                )
            out_path = args.out if args.out is not None else (tmp_path / 'smoke-cpu.zip')
            res = run_cpu_smoke_check(
                menu_path,
                out_path,
                arg_conditioning=args.arg_conditioning,
                contrastive_margin=args.contrastive_margin,
            )
            print(json.dumps(res, indent=2))
            return

    assert args.out is not None, '--out is required when fitting shards or episodes'

    dump_preds_arg = (
        None
        if args.dump_val_preds is None or str(args.dump_val_preds) in ('', 'none', 'null')
        else args.dump_val_preds
    )
    save_dir_arg = (
        None
        if args.save_dir is None or str(args.save_dir) in ('', 'none', 'null')
        else args.save_dir
    )
    pref_shards_arg = (
        None
        if args.pref_shards is None or str(args.pref_shards) in ('', 'none', 'null')
        else args.pref_shards
    )
    enable_val_head_arg = str(args.enable_value_head).strip().lower() in ('true', '1', 'yes', 'on')
    step_wm_refresh_arg = (
        None
        if args.enable_step_wm_refresh == 'auto'
        else (args.enable_step_wm_refresh == 'true')
    )
    if args.shards_dir is not None:
        res = fit_from_shards(
            shards_dir=args.shards_dir,
            out_zip=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            width=args.width,
            layers=args.layers,
            ff_width=args.ff_width,
            word_embed_dim=args.word_embed_dim,
            device_name=args.device,
            seed=args.seed,
            max_steps=args.max_steps,
            soup_out=args.soup_out,
            best_out=args.best_out,
            ckpt_dir=args.ckpt_dir,
            clean_ckpts=not args.keep_ckpts,
            dump_val_preds_path=dump_preds_arg,
            arg_conditioning=args.arg_conditioning,
            contrastive_margin=args.contrastive_margin,
            save_every_steps=args.save_every_steps,
            save_dir=save_dir_arg,
            pref_shards_dir=pref_shards_arg,
            pref_weight=args.pref_weight,
            pref_margin=args.pref_margin,
            vsa_margin_weight=args.vsa_margin_weight,
            enable_value_head=enable_val_head_arg,
            enable_step_wm_refresh=step_wm_refresh_arg,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if args.episodes is None or args.menu_json is None:
        raise SystemExit('Provide --shards-dir DIR, or (--episodes PATH --menu-json PATH), or --smoke-cpu')

    res = fit_episodes(
        menu_json_path=args.menu_json,
        episodes_path=args.episodes,
        out_zip=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        width=args.width,
        layers=args.layers,
        ff_width=args.ff_width,
        device_name=args.device,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
