"""Upgraded PyTorch Music Generation Models (Causal Transformer & Residual LSTM+Attention).

CPU-optimized for 16GB RAM laptops with key-transposition augmentation, cosine LR decay,
train/val split, checkpointing, early best-model saving, and legacy v1 compatibility.
"""
from __future__ import annotations

import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

from core.midi_io import midi_to_composition
from core.tokenizer import RemiTokenizer

torch.set_num_threads(max(1, min(6, (os.cpu_count() or 2) // 2)))

ARCH_PRESETS: dict[str, dict[str, dict[str, int | float]]] = {
    "transformer": {
        "lite":     {"d_model": 96,  "n_heads": 4, "n_layers": 2, "ff_mult": 2, "dropout": 0.15},
        "balanced": {"d_model": 128, "n_heads": 4, "n_layers": 3, "ff_mult": 3, "dropout": 0.18},
        "deep":     {"d_model": 192, "n_heads": 6, "n_layers": 4, "ff_mult": 3, "dropout": 0.20},
    },
    "lstm": {
        "lite":     {"d_model": 96,  "n_heads": 4, "n_layers": 2, "ff_mult": 2, "dropout": 0.15},
        "balanced": {"d_model": 160, "n_heads": 4, "n_layers": 2, "ff_mult": 2, "dropout": 0.20},
        "deep":     {"d_model": 224, "n_heads": 4, "n_layers": 3, "ff_mult": 2, "dropout": 0.22},
    },
}


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.15):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        hidden = d_model * ff_mult
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(attn))
        x = x + self.ff(self.ln2(x))
        return x


class HarmoniaTransformer(nn.Module):
    """Compact Pre-LN Causal Decoder Transformer optimized for CPU music composition."""

    def __init__(self, vocab_size: int, max_seq: int = 256, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 3, ff_mult: int = 3, dropout: float = 0.18):
        super().__init__()
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying keeps param count tight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.max_seq:
            idx = idx[:, -self.max_seq:]
            T = self.max_seq
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


class GrooveLSTM(nn.Module):
    """Upgraded Multi-Layer Residual LSTM + Causal Self-Attention head."""

    def __init__(self, vocab_size: int, max_seq: int = 256, d_model: int = 160,
                 n_heads: int = 4, n_layers: int = 2, ff_mult: int = 2, dropout: float = 0.20):
        super().__init__()
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            d_model, d_model, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.shape[1] > self.max_seq:
            idx = idx[:, -self.max_seq:]
        x = self.drop(self.tok_emb(idx))
        h, _ = self.lstm(x)
        x = self.ln1(x + self.drop(h))
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = self.ln2(x + self.drop(self.proj(attn)))
        return self.head(x)


def build_model(arch: str, vocab_size: int, max_seq: int, cfg: dict[str, Any]) -> nn.Module:
    if arch == "lstm":
        return GrooveLSTM(
            vocab_size=vocab_size,
            max_seq=max_seq,
            d_model=int(cfg["d_model"]),
            n_heads=int(cfg["n_heads"]),
            n_layers=int(cfg["n_layers"]),
            ff_mult=int(cfg.get("ff_mult", 2)),
            dropout=float(cfg["dropout"]),
        )
    return HarmoniaTransformer(
        vocab_size=vocab_size,
        max_seq=max_seq,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        ff_mult=int(cfg.get("ff_mult", 3)),
        dropout=float(cfg["dropout"]),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_windows(token_streams: list[list[int]], seq_len: int, stride: int, pad_id: int,
                  max_windows: int = 12000) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for ids in token_streams:
        if len(ids) < 6:
            continue
        if len(ids) <= seq_len:
            pad_len = seq_len + 1 - len(ids)
            full = ids + [pad_id] * pad_len
            xs.append(full[:seq_len])
            ys.append(full[1:seq_len + 1])
            continue
        for i in range(0, len(ids) - seq_len, stride):
            chunk = ids[i:i + seq_len + 1]
            if len(chunk) < seq_len + 1:
                chunk = chunk + [pad_id] * (seq_len + 1 - len(chunk))
            xs.append(chunk[:seq_len])
            ys.append(chunk[1:seq_len + 1])
        # Always include the final cadence/ending
        tail = ids[-(seq_len + 1):]
        xs.append(tail[:seq_len])
        ys.append(tail[1:seq_len + 1])

    if not xs:
        return torch.empty((0, seq_len), dtype=torch.long), torch.empty((0, seq_len), dtype=torch.long)

    if len(xs) > max_windows:
        idxs = random.sample(range(len(xs)), max_windows)
        xs = [xs[i] for i in idxs]
        ys = [ys[i] for i in idxs]

    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def train_model(
    midi_paths: list[str | Path],
    arch: str = "transformer",
    size_preset: str = "balanced",
    epochs: int = 25,
    seq_len: int = 96,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    val_split: float = 0.15,
    augment_transpose: bool = True,
    stride: int = 24,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 0,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train a REMI multi-track PyTorch music model on CPU with validation & live metrics."""
    if not midi_paths:
        raise ValueError("Select at least one valid MIDI file to train.")

    tok = RemiTokenizer()
    comps = []
    errors = []
    for p in midi_paths:
        try:
            comp = midi_to_composition(p)
            if sum(len(t.get("notes", [])) for t in comp.get("tracks", [])) >= 4:
                comps.append(comp)
        except Exception as e:
            errors.append(f"{Path(p).name}: {e}")
    if not comps:
        raise ValueError(f"No valid MIDI files with 4+ notes could be parsed. {'; '.join(errors[:2])}")

    # Collect original token streams + learned chord transitions + seed motifs
    base_streams: list[list[int]] = []
    chord_seqs: list[list[str]] = []
    seeds: list[list[int]] = []
    for comp in comps:
        ids, cseq = tok.encode_composition(comp, transpose=0, max_bars=48)
        if len(ids) >= 8:
            base_streams.append(ids)
            if cseq:
                chord_seqs.append(cseq)
            seeds.append(ids[:min(48, len(ids))])

    if not base_streams:
        raise ValueError("Uploaded MIDI files produced empty token sequences.")

    # Split train/val before augmentation to avoid leakage when multiple files exist
    streams_idx = list(range(len(base_streams)))
    random.shuffle(streams_idx)
    if len(base_streams) >= 4:
        n_val = max(1, int(round(len(base_streams) * val_split)))
        val_comps = [comps[i] for i in streams_idx[:n_val]]
        train_comps = [comps[i] for i in streams_idx[n_val:]]
    else:
        val_comps = []
        train_comps = comps

    # Augment training set with transposition shifts (keep laptop CPU runs snappy!)
    shifts = [0, -2, 2] if augment_transpose and len(train_comps) <= 25 else ([0, 2] if augment_transpose else [0])
    train_streams: list[list[int]] = []
    for comp in train_comps:
        for sh in shifts:
            ids, _ = tok.encode_composition(comp, transpose=sh, max_bars=48)
            if len(ids) >= 8:
                train_streams.append(ids)

    seq_len = max(32, min(256, int(seq_len)))
    stride = max(16, min(seq_len, max(int(stride), seq_len // 2)))
    max_w = 1800 if size_preset == "lite" else (3600 if size_preset == "balanced" else 6000)
    x_tr, y_tr = _make_windows(train_streams, seq_len, stride, tok.pad_id, max_windows=max_w)
    if len(x_tr) == 0:
        raise ValueError("Not enough musical tokens to build training windows.")

    if val_comps:
        val_streams = [tok.encode_composition(c, transpose=0, max_bars=48)[0] for c in val_comps]
        x_va, y_va = _make_windows(val_streams, seq_len, stride, tok.pad_id, max_windows=2000)
    elif len(x_tr) >= 6:
        # Small dataset fallback: hold out 15% of windows for real validation loss tracking
        perm = torch.randperm(len(x_tr))
        n_val = max(1, int(len(x_tr) * max(0.1, min(0.25, val_split))))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        x_va, y_va = x_tr[va_idx], y_tr[va_idx]
        x_tr, y_tr = x_tr[tr_idx], y_tr[tr_idx]
    else:
        x_va, y_va = x_tr, y_tr

    arch = arch if arch in ARCH_PRESETS else "transformer"
    size_preset = size_preset if size_preset in ARCH_PRESETS[arch] else "balanced"
    model_cfg = dict(ARCH_PRESETS[arch][size_preset])
    net = build_model(arch, tok.vocab_size, seq_len, model_cfg)
    param_count = count_parameters(net)

    optimizer = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=0.02, betas=(0.9, 0.95))
    warmup_epochs = max(1, int(epochs * 0.08))

    def lr_at(ep: int) -> float:
        if ep < warmup_epochs:
            return float(lr) * (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return float(lr) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    start_time = time.time()
    bs = max(4, min(64, int(batch_size)))
    if checkpoint_dir:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    chord_trans = tok.chord_transition_matrix(chord_seqs)
    epochs_done = 0

    for epoch in range(epochs):
        if cancel_event and cancel_event.is_set():
            break
        cur_lr = lr_at(epoch)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        net.train()
        perm = torch.randperm(len(x_tr))
        tr_loss_sum = 0.0
        tr_tok_correct = 0
        tr_tok_total = 0
        tr_samples = 0

        for idxs in perm.split(bs):
            if cancel_event and cancel_event.is_set():
                break
            xb, yb = x_tr[idxs], y_tr[idxs]
            logits = net(xb)
            loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1), ignore_index=tok.pad_id)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

            n_b = len(idxs)
            tr_loss_sum += float(loss.item()) * n_b
            tr_samples += n_b
            with torch.no_grad():
                mask = yb != tok.pad_id
                preds = logits.argmax(dim=-1)
                tr_tok_correct += int((preds[mask] == yb[mask]).sum().item())
                tr_tok_total += int(mask.sum().item())

        if tr_samples == 0:
            break
        train_loss = tr_loss_sum / tr_samples
        train_acc = tr_tok_correct / max(1, tr_tok_total)

        # Validation pass
        net.eval()
        va_loss_sum = 0.0
        va_tok_correct = 0
        va_tok_total = 0
        va_samples = 0
        with torch.no_grad():
            for i in range(0, len(x_va), bs):
                xb, yb = x_va[i:i + bs], y_va[i:i + bs]
                logits = net(xb)
                loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1), ignore_index=tok.pad_id)
                n_b = len(xb)
                va_loss_sum += float(loss.item()) * n_b
                va_samples += n_b
                mask = yb != tok.pad_id
                preds = logits.argmax(dim=-1)
                va_tok_correct += int((preds[mask] == yb[mask]).sum().item())
                va_tok_total += int(mask.sum().item())

        val_loss = va_loss_sum / max(1, va_samples)
        val_acc = va_tok_correct / max(1, va_tok_total)
        ppl = min(999.0, math.exp(min(6.9, val_loss)))

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        epochs_done = epoch + 1
        elapsed = time.time() - start_time
        eta = (elapsed / epochs_done) * max(0, epochs - epochs_done)
        entry = {
            "epoch": epochs_done,
            "total_epochs": epochs,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "perplexity": round(ppl, 2),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "lr": round(cur_lr, 6),
            "elapsed_sec": round(elapsed, 2),
            "eta_sec": round(eta, 1),
            "is_best": val_loss <= best_val_loss,
        }
        history.append(entry)

        if checkpoint_dir and checkpoint_every > 0 and epochs_done % checkpoint_every == 0:
            ep_ckpt = {
                "format": "violet_remi_v2",
                "arch": arch,
                "size_preset": size_preset,
                "seq_len": seq_len,
                "model_cfg": model_cfg,
                "vocab_size": tok.vocab_size,
                "state": best_state,
                "chord_transitions": chord_trans,
                "seeds": seeds[:12],
                "param_count": param_count,
                "epoch": epochs_done,
            }
            torch.save(ep_ckpt, Path(checkpoint_dir) / f"ckpt_ep{epochs_done}.pt")

        if progress_cb:
            progress_cb(entry)

    # Restore best weights
    net.load_state_dict(best_state)
    ckpt = {
        "format": "violet_remi_v2",
        "arch": arch,
        "size_preset": size_preset,
        "seq_len": seq_len,
        "model_cfg": model_cfg,
        "vocab_size": tok.vocab_size,
        "state": best_state,
        "chord_transitions": chord_trans,
        "seeds": seeds[:20],
        "param_count": param_count,
        "epochs_completed": epochs_done,
        "best_val_loss": round(best_val_loss, 4),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "perplexity": history[-1]["perplexity"] if history else None,
        "train_files": [Path(p).name for p in midi_paths],
        "history": history,
    }
    return ckpt, history


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=True)


def save_checkpoint(ckpt: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(p))
    return p


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    recent_ids: list[int],
    repetition_penalty: float,
    allowed_ids: list[int] | None = None,
    bias_map: dict[int, float] | None = None,
) -> int:
    scores = logits.clone().float()
    if repetition_penalty > 1.0 and recent_ids:
        seen = set(recent_ids[-32:])
        for tid in seen:
            if 0 <= tid < scores.numel():
                if scores[tid] > 0:
                    scores[tid] /= repetition_penalty
                else:
                    scores[tid] *= repetition_penalty
    if bias_map:
        for tid, delta in bias_map.items():
            if 0 <= tid < scores.numel():
                scores[tid] += delta
    if allowed_ids is not None:
        mask = torch.full_like(scores, float("-inf"))
        mask[allowed_ids] = scores[allowed_ids]
        scores = mask

    scores = scores / max(0.08, float(temperature))

    if top_k > 0 and top_k < scores.numel():
        v, _ = torch.topk(scores, min(top_k, scores.numel()))
        scores[scores < v[-1]] = float("-inf")

    probs = F.softmax(scores, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs[remove] = 0.0
        s = sorted_probs.sum()
        if s > 1e-8:
            sorted_probs /= s
            pick = int(torch.multinomial(sorted_probs, 1).item())
            return int(sorted_idx[pick].item())

    if torch.isnan(probs).any() or probs.sum() <= 1e-9:
        return int(logits.argmax().item())
    return int(torch.multinomial(probs, 1).item())


def generate_remi_tokens(
    ckpt: dict[str, Any],
    seed_tokens: list[int] | None = None,
    max_new_tokens: int = 180,
    temperature: float = 0.9,
    top_k: int = 24,
    top_p: float = 0.92,
    repetition_penalty: float = 1.12,
    scale_pcs: set[int] | None = None,
    chord_pcs: set[int] | None = None,
    consistency: float = 0.7,
    target_role: str | None = None,
) -> list[int]:
    """Generate structured REMI tokens with grammar masking & harmonic logit guidance."""
    tok = RemiTokenizer()
    arch = ckpt.get("arch", "transformer")
    seq_len = int(ckpt.get("seq_len", 96))
    net = build_model(arch, tok.vocab_size, seq_len, ckpt["model_cfg"])
    net.load_state_dict(ckpt["state"])
    net.eval()

    ids = list(seed_tokens) if seed_tokens else list(random.choice(ckpt.get("seeds") or [[tok.bos_id, tok.bar_id]]))
    if not ids:
        ids = [tok.bos_id, tok.bar_id]

    # Build soft harmonic guidance bias for pitched notes
    pitch_bias: dict[int, float] = {}
    if scale_pcs and consistency > 0.05:
        for p in range(24, 109):
            tid = tok.tok2id[f"PITCH_{p}"]
            pc = p % 12
            if chord_pcs and pc in chord_pcs:
                pitch_bias[tid] = 2.6 * consistency
            elif pc in scale_pcs:
                pitch_bias[tid] = 1.4 * consistency
            else:
                pitch_bias[tid] = -2.8 * consistency

    # Lightweight REMI state machine guarantees syntactically valid note triplets!
    last_tok = tok.id2tok.get(ids[-1], "BAR")
    if last_tok.startswith("PITCH_") or last_tok.startswith("DRUM_"):
        expect = "dur"
    elif last_tok.startswith("DUR_"):
        expect = "vel"
    elif last_tok.startswith("POS_"):
        expect = "trk"
    elif last_tok.startswith("CHORD_"):
        expect = "pos"
    elif last_tok == "BAR":
        expect = "chord"
    else:
        expect = "any"

    generated: list[int] = []
    cur_role = target_role or "melody"
    with torch.no_grad():
        for _ in range(max_new_tokens):
            inp = torch.tensor([ids[-seq_len:]], dtype=torch.long)
            logits = net(inp)[0, -1]

            bias: dict[int, float] | None = None
            if expect == "chord":
                allowed = tok.chord_ids
            elif expect == "pos":
                allowed = tok.pos_ids + [tok.bar_id]
            elif expect == "trk":
                allowed = [tok.tok2id[f"TRK_{target_role}"]] if target_role else tok.trk_ids
            elif expect == "note":
                if cur_role == "drums":
                    allowed = tok.drum_ids
                else:
                    allowed = tok.pitch_ids
                    bias = pitch_bias
            elif expect == "dur":
                allowed = tok.dur_ids
            elif expect == "vel":
                allowed = tok.vel_ids
            else:
                allowed = tok.pos_ids + [tok.bar_id] + (
                    [tok.tok2id[f"TRK_{target_role}"]] if target_role else tok.trk_ids
                )

            nxt = _sample_next_token(
                logits, temperature, top_k, top_p,
                generated, repetition_penalty,
                allowed_ids=allowed, bias_map=bias,
            )
            ids.append(nxt)
            generated.append(nxt)
            tname = tok.id2tok.get(nxt, "")

            if tname == "BAR":
                expect = "chord"
            elif tname.startswith("CHORD_"):
                expect = "pos"
            elif tname.startswith("POS_"):
                expect = "trk"
            elif tname.startswith("TRK_"):
                cur_role = tname.split("_")[1]
                expect = "note"
            elif tname.startswith("PITCH_") or tname.startswith("DRUM_"):
                expect = "dur"
            elif tname.startswith("DUR_"):
                expect = "vel"
            elif tname.startswith("VEL_"):
                expect = "any"
            elif tname == "<EOS>":
                break
    return generated
