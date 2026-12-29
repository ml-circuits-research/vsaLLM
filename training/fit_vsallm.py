#!/usr/bin/env python3
"""Standalone PyTorch trainer for vsaLLM (`training/fit_vsallm.py`) — vsaLLM-proposal.md §5 & §6.

Builds vsaLLM's OWN standalone vocabulary (`vocab.json`) and quantized int8+scale word-meaning table (`said`)
alongside quantized policy weights (`weights`) and `manifest.json` in a single self-contained `.zip` archive
loadable directly by `src/vsa/network.mjs` in Node and the browser Web Worker!

Supports:
  - Run A (Core) & Run B (Dialogue): supervised multi-step VSA call vector + spherical tool/role cross-entropy loss
  - Run C (Preferences): pairwise preference margin loss over preferred vs rejected candidate call plans
  - Built-in Research Instrumentation logging: Geometric VSA Perplexity (`vsa_ppl`) and Cosine Resonance Margin (`op_margin`, `role_margin`)

Heavy GPU runs MUST be launched via `pworker`; `--smoke-cpu` runs a <5s deterministic CPU verification check.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def seed_of(text: str) -> int:
    """Exact 32-bit FNV-1a hash matching `src/vsa/encoder.mjs` `seed()`."""
    h = 2166136261
    for c in text.encode('utf-8'):
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h or 1


def atoms_of(seeds: list[int] | np.ndarray, dim: int) -> np.ndarray:
    """Exact bipolar {-1, +1} HRR/MAP atom generator matching `src/vsa/encoder.mjs` `atomBytes()`."""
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
        # x: [B, L, W]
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
    ):
        super().__init__()
        self.dim = int(menu['dim'])
        self.width = width
        self.constants = int(menu['constants'])
        self.arity = max(len(s) for s in menu['slots'])

        self.messages = nn.Embedding(2 * (len(roles) + 1), width)
        nn.init.normal_(self.messages.weight, std=width ** -0.5)
        with torch.no_grad():
            self.messages.weight[:2].zero_()

        self.bundle = nn.Linear(self.dim, width, bias=False)
        # Standalone trainable word-piece table projected to `width` and quantized into `said` on export
        self.word_pieces = nn.Embedding(vocab_size, word_embed_dim)
        nn.init.normal_(self.word_pieces.weight, std=0.04)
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
        self.sure = nn.Parameter(torch.tensor(math.log(24.0)))  # learnable spherical concentration

        code = lambda texts: torch.from_numpy(
            atoms_of([seed_of(t) if t else 0 for t in texts], self.dim)
        ).float()
        kind = code(['rtype'])[0]
        tools = kind * code(['v' + (o or 'STOP') for o in menu['ops']])
        slot_tensors = torch.stack([
            code([f'r{json.dumps([o, k, "ref", 0], separators=(",", ":"))}' for k in ks] + [''] * (self.arity - len(ks)))
            for o, ks in zip(menu['ops'], menu['slots'])
        ])
        self.register_buffer('tools', tools, persistent=False)
        self.register_buffer('slots', slot_tensors, persistent=False)
        self.register_buffer('domain', torch.tensor(menu['domain'], dtype=torch.bool), persistent=False)

    def forward_sequence(
        self,
        wire_bundles: torch.Tensor,
        piece_ids: torch.Tensor,
        piece_mask: torch.Tensor,
        decision_steps: torch.Tensor,
        wire_types: torch.Tensor,
        target_ops: torch.Tensor | None = None,
    ):
        """
        wire_bundles: [B, N, D] normalized VSA wire bundles (constants + session + input + execution)
        piece_ids:    [B, N, P] wordpiece IDs per wire cell
        piece_mask:   [B, N, P] float weights summing to 1 over active pieces of a `vm.value` / `wm.*` cell
        decision_steps: [B] index of current decision position in sequence (after `constants`)
        wire_types:   [B, N] integer class index per wire
        """
        word_vec = (self.word_pieces(piece_ids) * piece_mask.unsqueeze(-1)).sum(dim=2)
        has_words = (piece_mask.sum(dim=2, keepdim=True) > 0).float()
        x = self.start(self.bundle(wire_bundles) + self.meaning(word_vec) * has_words)

        seq = x[:, self.constants:]
        for blk in self.blocks:
            seq = blk(seq)
        features = self.read(seq)
        all_cells = torch.cat([x[:, :self.constants], features], dim=1)
        keys = self.keys(all_cells)

        bsz = wire_bundles.shape[0]
        batch_idx = torch.arange(bsz, device=wire_bundles.device)
        state = features[batch_idx, decision_steps]

        call = F.normalize(self.write(state.float()), dim=-1)
        codes = F.normalize(self.point(keys.float()), dim=-1)
        tool_cos = (call @ self.tools.T) * (self.dim ** -0.5)

        chosen_ops = tool_cos.argmax(dim=-1) if target_ops is None else target_ops
        allowed = self.domain[chosen_ops].gather(
            2, wire_types[:, None, :].expand(-1, self.arity, -1).long()
        )
        pos_grid = torch.arange(keys.shape[1], device=keys.device)[None, None, :]
        allowed = allowed & (pos_grid < (self.constants + decision_steps[:, None, None]))

        # Unbind each role slot: [B, A, D] * [B, 1, D] -> cosine similarity against [B, N, D]
        unbound = call[:, None, :] * self.slots[chosen_ops]
        role_cos = torch.bmm(unbound, codes.transpose(1, 2))
        role_cos_masked = role_cos.masked_fill(~allowed, -1e4)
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
    ):
        call, codes, tool_cos, role_cos, _ = self.forward_sequence(
            wire_bundles, piece_ids, piece_mask, decision_steps, wire_types, target_ops=gold_ops
        )
        bsz = len(gold_ops)
        rows = torch.arange(bsz, device=gold_ops.device)[:, None]
        given = gold_args >= 0
        clamped_gold = gold_args.clamp_min(0)
        target_codes = codes.detach()[rows, clamped_gold] * (self.dim ** 0.5)
        gold_wire_vec = self.tools[gold_ops] + (self.slots[gold_ops] * target_codes * given.unsqueeze(-1)).sum(dim=1)

        scale = self.sure.exp().clamp(4.0, 64.0)
        vec_loss = (1.0 - F.cosine_similarity(call, gold_wire_vec, dim=-1)).mean()
        op_loss = F.cross_entropy(tool_cos * scale, gold_ops)

        if given.any():
            active_scores = role_cos[given]
            active_scores = torch.where(active_scores > -9e3, active_scores * scale, active_scores)
            arg_loss = F.cross_entropy(active_scores, gold_args[given], reduction='sum') / bsz
        else:
            arg_loss = torch.zeros((), device=gold_ops.device)

        loss = vec_loss + op_loss + arg_loss

        # Research metrics: Geometric VSA Perplexity (beta = sqrt(D)) and Cosine Resonance Margin (top1 - top2)
        with torch.no_grad():
            beta = math.sqrt(self.dim)
            probs = F.softmax(tool_cos * beta, dim=-1)
            entropy = -(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1)
            vsa_ppl = entropy.exp().mean().item()
            top2 = torch.topk(tool_cos, k=min(2, tool_cos.shape[-1]), dim=-1).values
            op_margin = (top2[:, 0] - top2[:, 1]).mean().item() if top2.shape[-1] > 1 else 1.0
            op_acc = (tool_cos.argmax(dim=-1) == gold_ops).float().mean().item()

        return loss, {'vsa_ppl': vsa_ppl, 'op_margin': op_margin, 'op_acc': op_acc}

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
        """Run C · Pairwise preference margin loss over preferred vs rejected candidate plans on the same state."""
        _, _, tool_cos, _, _ = self.forward_sequence(
            wire_bundles, piece_ids, piece_mask, decision_steps, wire_types
        )
        idx = torch.arange(len(preferred_ops), device=preferred_ops.device)
        pref_score = tool_cos[idx, preferred_ops]
        rej_score = tool_cos[idx, rejected_ops]
        return F.relu(margin - (pref_score - rej_score)).mean()


def export_vsallm_archive(
    model: VsaLlmPolicy,
    menu: dict,
    wires: list,
    roles: list[int],
    vocab: list[str],
    archive_path: Path,
    untrained: bool = False,
):
    """Export standalone quantized `.zip` archive (`manifest.json`, `weights`, `said`, `vocab.json`)."""
    excluded_prefixes = ('word_pieces.', 'meaning.', 'sure')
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

    # Build vsaLLM's OWN standalone quantized word table (`said` + `vocab.json`)
    with torch.no_grad():
        projected = (model.word_pieces.weight.detach() @ model.meaning.weight.detach().T).cpu().float().numpy()
    w_scale = np.maximum(np.abs(projected).max(axis=1, keepdims=True), 1e-12) / 127.0
    w_quant = np.rint(projected / w_scale).clip(-127, 127).astype('i1')
    said_bytes = w_scale.astype('<f4').tobytes() + w_quant.tobytes()

    manifest = {
        'mode': 'vsaLLM',
        'contract': 'vsaLLM-v1',
        'untrained': bool(untrained),
        'dataset': menu['dataset'],
        'variant': 'twice',
        'order': 'links',
        'holes': True,
        'wires': wires,
        'roles': roles,
        'tensors': tensors_meta,
        'said': {
            'pieces': len(vocab),
            'width': model.width,
            'shared': False,
            'inferredSummary': True,
        },
    }

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, 'w') as zf:
        zf.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('weights', bytes(body), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('said', said_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr('vocab.json', json.dumps(vocab, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    return {'archive': str(archive_path), 'bytes': archive_path.stat().st_size, 'sha256': sha}


def run_cpu_smoke_check(menu_json_path: Path, out_zip: Path):
    """Fast <3s CPU verification of forward pass, supervised + preference loss, research metrics, and archive export."""
    torch.manual_seed(20261229)
    meta = json.loads(menu_json_path.read_text())
    menu = meta['menu']
    wires = meta['wires']
    roles = [seed_of('r' + json.dumps([*w, 0], separators=(',', ':'))) for w in wires]
    vocab = ['[PAD]', '[UNK]', 'riga', 'oslo', 'nights', 'longer', 'backwards', 'yes', 'happier', 'hello', 'two', 'five']

    model = VsaLlmPolicy(menu, roles, vocab_size=len(vocab), width=192, layers=2, ff_width=384, word_embed_dim=64)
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

    # Target: STOP (0) and dialog-say / session-remember
    gold_ops = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    arity = max(len(s) for s in menu['slots'])
    gold_args = torch.full((bsz, arity), -1, dtype=torch.long)

    metrics_log = []
    for _ in range(3):
        opt.zero_grad()
        sup_loss, metrics = model.supervised_loss_and_metrics(
            bundles, piece_ids, piece_mask, steps, types, gold_ops, gold_args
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


def bundle_pairs_np(pairs_list: list[list[int]], dim: int, atom_cache: dict[int, np.ndarray]) -> np.ndarray:
    """Compute exact normalized VSA bipolar bundle matching `src/vsa/encoder.mjs` `bundle()` * `1/sqrt(len)`."""
    if not pairs_list:
        return np.zeros(dim, dtype=np.float32)
    missing = [s for p in pairs_list for s in p if s not in atom_cache]
    if missing:
        uniq = list(set(missing))
        vecs = atoms_of(uniq, dim).astype(np.float32)
        for s, v in zip(uniq, vecs):
            atom_cache[s] = v
    acc = np.zeros(dim, dtype=np.float32)
    for r, v in pairs_list:
        acc += atom_cache[r] * atom_cache[v]
    return acc / math.sqrt(max(1, len(pairs_list)))


def build_vocab_from_episodes(episodes: list[dict], max_vocab: int = 16384) -> list[str]:
    """Build standalone lowercase word vocabulary from packed training episodes (zero external archive dependency)."""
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
    # Include single ASCII characters so WordPiece subword fallback covers unseen words cleanly
    for ch in 'abcdefghijklmnopqrstuvwxyz0123456789-_/':
        vocab.append(ch)
        vocab.append('##' + ch)
    seen = set(vocab)
    for w, _ in counts.most_common(max_vocab):
        if w not in seen and len(vocab) < max_vocab:
            seen.add(w)
            vocab.append(w)
    return vocab


def wordpiece_ids_for_text(text: str, vocab_map: dict[str, int], max_pieces: int = 12) -> tuple[list[int], list[float]]:
    """Exact greedy WordPiece tokenizer matching `src/vsa/words.mjs` `pieces()` + uniform word/piece share."""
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
        runs = re.findall(r'[^\s\w]|[\w]+', plain)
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

    atom_cache: dict[int, np.ndarray] = {}
    const_bundles = np.stack(
        [bundle_pairs_np(c['pairs'], dim, atom_cache) for c in const_cells]
        if len(const_cells) == n_const
        else [np.zeros(dim, dtype=np.float32) for _ in range(n_const)]
    )
    const_types = np.array(
        [max(0, menu['classes'].index(pub['type'])) if pub['type'] in menu['classes'] else 0 for pub in menu['public']],
        dtype=np.int64,
    )

    # Flatten decision rows across episodes
    max_pieces = 12
    samples = []
    for ep in episodes:
        cells = ep['packed']['cells']
        seq_len = len(cells)
        ep_bundles = np.stack([bundle_pairs_np(c['pairs'], dim, atom_cache) if not c['gone'] else np.zeros(dim, np.float32) for c in cells])
        p_ids = np.zeros((seq_len, max_pieces), dtype=np.int64)
        p_wts = np.zeros((seq_len, max_pieces), dtype=np.float32)
        for ci, c in enumerate(cells):
            if c.get('text') and not c['gone']:
                ids_c, wts_c = wordpiece_ids_for_text(c['text'], vocab_map, max_pieces)
                p_ids[ci] = ids_c
                p_wts[ci] = wts_c
        ep_types = np.asarray(ep['types'], dtype=np.int64)
        for dec in ep['decisions']:
            t = dec['target']  # [step, op, arg0, arg1, ...]
            samples.append((ep_bundles, p_ids, p_wts, ep_types, int(t[0]), int(t[1]), t[2:2 + arity]))

    model = VsaLlmPolicy(menu, roles, vocab_size=len(vocab), width=width, layers=layers, ff_width=ff_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * math.ceil(len(samples) / batch_size)))

    history_log = []
    rng = np.random.default_rng(seed)

    for ep_num in range(1, epochs + 1):
        order = rng.permutation(len(samples))
        tot_loss, tot_ppl, tot_margin, tot_acc, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for start_i in range(0, len(order), batch_size):
            batch_idx = order[start_i:start_i + batch_size]
            batch_rows = [samples[k] for k in batch_idx]
            max_seq = max(r[0].shape[0] for r in batch_rows)
            bsz = len(batch_rows)

            b_bundles = np.zeros((bsz, n_const + max_seq, dim), dtype=np.float32)
            b_bundles[:, :n_const, :] = const_bundles[None, :, :]
            b_pids = np.zeros((bsz, n_const + max_seq, max_pieces), dtype=np.int64)
            b_pwts = np.zeros((bsz, n_const + max_seq, max_pieces), dtype=np.float32)
            b_types = np.zeros((bsz, n_const + max_seq), dtype=np.int64)
            b_types[:, :n_const] = const_types[None, :]
            b_steps = np.zeros(bsz, dtype=np.int64)
            b_ops = np.zeros(bsz, dtype=np.int64)
            b_args = np.full((bsz, arity), -1, dtype=np.int64)

            for bi, (eb, pids, pwts, etypes, stp, gop, gargs) in enumerate(batch_rows):
                sl = eb.shape[0]
                b_bundles[bi, n_const:n_const + sl] = eb
                b_pids[bi, n_const:n_const + sl] = pids
                b_pwts[bi, n_const:n_const + sl] = pwts
                b_types[bi, :len(etypes)] = etypes
                b_steps[bi] = stp
                b_ops[bi] = gop
                b_args[bi, :len(gargs)] = gargs

            optimizer.zero_grad()
            loss, metrics = model.supervised_loss_and_metrics(
                torch.from_numpy(b_bundles).to(device),
                torch.from_numpy(b_pids).to(device),
                torch.from_numpy(b_pwts).to(device),
                torch.from_numpy(b_steps).to(device),
                torch.from_numpy(b_types).to(device),
                torch.from_numpy(b_ops).to(device),
                torch.from_numpy(b_args).to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tot_loss += float(loss.item())
            tot_ppl += metrics['vsa_ppl']
            tot_margin += metrics['op_margin']
            tot_acc += metrics['op_acc']
            n_batches += 1

        row_log = {
            'epoch': ep_num,
            'decisions': len(samples),
            'loss': round(tot_loss / max(1, n_batches), 4),
            'vsa_ppl': round(tot_ppl / max(1, n_batches), 4),
            'op_margin': round(tot_margin / max(1, n_batches), 4),
            'op_acc': round(tot_acc / max(1, n_batches), 4),
        }
        history_log.append(row_log)
        print(json.dumps(row_log), flush=True)

    exported = export_vsallm_archive(model, menu, wires, roles, vocab, out_zip, untrained=False)
    return {'device': str(device), 'vocabSize': len(vocab), 'decisions': len(samples), 'epochs': history_log, 'exported': exported}


def main():
    parser = argparse.ArgumentParser(description='Standalone PyTorch trainer for vsaLLM')
    parser.add_argument('--menu-json', type=Path, required=True, help='Path to compiled menu.json')
    parser.add_argument('--episodes', type=Path, default=None, help='Path to packed episodes.jsonl from replay-and-pack.mjs')
    parser.add_argument('--out', type=Path, required=True, help='Output .zip archive path')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--ff-width', type=int, default=768)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--smoke-cpu', action='store_true', help='Run fast <3s CPU verification check')
    args = parser.parse_args()

    if args.smoke_cpu:
        res = run_cpu_smoke_check(args.menu_json, args.out)
        print(json.dumps(res, indent=2))
        return

    if args.episodes is None:
        raise SystemExit('Provide --episodes PATH (produced by node training/replay-and-pack.mjs) or --smoke-cpu')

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
