#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xandra_worker.py — v15.3.1-final (TCA Self-Contained / Hardened)
Layer 1: HEPL | Layer 2: Meta-Memory B + CDD | Layer 3: LDR
كل المعمارية مضمّنة داخل هذا الملف — لا تنزيل ملفات معمارية من HF.

إصلاحات v15.3.1-final عن v15.2:
  * SAFETY_START_STEP=1200 (يتجنب kill مبكر بسبب انحياز M_real خلال أول 1000 خطوة)
  * drift > 0.20 في sanity_check يُصبح تحذيراً فقط (ليس فشلاً)
  * head(steered) مباشرة — hidden_states يخرج من hepl.norm بالفعل
  * targets=None لـ HEPL + CE مُقطَّع + scalars فقط لـ DataParallel
  * عداد TCA مستقل + حماية latest.pt / latest_good.pt
  * حجر صحي لنسخ v15_0 / v15_1 / v15_2 المعطوبة
"""
import os
import sys
import json
import time
import math
import random
import warnings
import traceback
from datetime import datetime, timezone, timedelta

NL = chr(10)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


def _install(package):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])


for _pkg in ["huggingface_hub", "transformers", "pandas", "pyarrow"]:
    try:
        __import__(_pkg)
    except ImportError:
        _install(_pkg)

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import hf_hub_download, upload_file
from transformers import AutoTokenizer


# ══════════════════════════════════════════════════════════════════════════════
# Layer 1 — HEPL
# ══════════════════════════════════════════════════════════════════════════════
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm.to(x.dtype)) * self.weight


def precompute_rope_frequencies(dim, max_seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def apply_rope(x, cos, sin):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class CausalGroupedQueryAttention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, max_seq_len=2048):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        cos, sin = precompute_rope_frequencies(self.head_dim, max_seq_len)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class SwiGLUExpert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LocalRelationalGAT(nn.Module):
    def __init__(self, dim, window_size=32, head_dim=64):
        super().__init__()
        self.window_size = window_size
        self.head_dim = head_dim
        self.wq_edge = nn.Linear(dim, head_dim, bias=False)
        self.wk_edge = nn.Linear(dim, head_dim, bias=False)
        self.wv_rel = nn.Linear(dim, dim, bias=False)
        self.b_rel = nn.Parameter(torch.zeros(1))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNorm(dim)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.norm(x)
        q = self.wq_edge(h)
        k = self.wk_edge(h)
        v = self.wv_rel(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + self.b_rel
        idx = torch.arange(T, device=x.device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)
        valid_mask = (dist > 0) & (dist <= self.window_size)
        adj = torch.sigmoid(scores) * valid_mask.unsqueeze(0).to(scores.dtype)
        denom = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        weights = adj / denom
        rel_msg = torch.matmul(weights, v)
        return x + self.out_proj(rel_msg)


class CrossManifoldAttention(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)

    def forward(self, h_rat, other_manifolds):
        B, T, D = h_rat.shape
        q = self.wq(self.norm_q(h_rat)).view(B * T, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv_in = self.norm_kv(other_manifolds).view(B * T, 3, D)
        k = self.wk(kv_in).view(B * T, 3, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(kv_in).view(B * T, 3, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return h_rat + self.wo(attn_out)


class ConditionalSparseGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.w_gate = nn.Linear(dim, 4, bias=False)
        self.mask_controller = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.SiLU(), nn.Linear(dim // 4, 4)
        )
        nn.init.constant_(self.mask_controller[-1].bias, -2.0)
        self.register_buffer(
            "_m_real_init_bias",
            torch.tensor([math.log(7.0), 0.0, 0.0, 0.0]),
            persistent=False,
        )

    def _compute_soft_weights(self, logits_fp32, mask_logits_fp32,
                              deterministic_flag=None, training=True):
        if training:
            u = torch.rand_like(mask_logits_fp32).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            mu = torch.sigmoid((mask_logits_fp32 + gumbel) / 1.0)
        else:
            mu = torch.sigmoid(mask_logits_fp32)
        if deterministic_flag is not None:
            hard_imag_mask = torch.zeros_like(mu)
            hard_imag_mask[..., 2] = deterministic_flag.float().unsqueeze(-1)
            mu = torch.maximum(mu, hard_imag_mask)
        masked_logits = (1.0 - mu) * logits_fp32 - (mu * 1e4)
        return F.softmax(masked_logits, dim=-1)

    def _compute_topk_weights(self, soft_probs, step):
        eps = max(0.05, 0.20 - 0.001 * step)
        top2_vals, top2_idx = torch.topk(soft_probs, k=2, dim=-1)
        p1 = top2_vals[..., 0:1]
        p2 = top2_vals[..., 1:2]
        use_k2 = ((p1 - p2) < eps).float()
        w1 = p1
        w2 = p2 * use_k2
        denom = (w1 + w2).clamp(min=1e-8)
        sparse_weights = torch.zeros_like(soft_probs)
        sparse_weights.scatter_(-1, top2_idx[..., 0:1], w1 / denom)
        sparse_weights.scatter_(-1, top2_idx[..., 1:2], w2 / denom)
        return sparse_weights

    def forward(self, x, step=0, deterministic_flag=None):
        with torch.amp.autocast('cuda', enabled=False):
            x_fp32 = x.float()
            logits_fp32 = self.w_gate(x_fp32)
            mask_logits_fp32 = self.mask_controller(x_fp32)
            if hasattr(self, "_m_real_init_bias") and self.training:
                anneal = max(0.0, 1.0 - step / 1000.0)
                if anneal > 0:
                    logits_fp32 = logits_fp32 + anneal * self._m_real_init_bias
            soft_probs = self._compute_soft_weights(
                logits_fp32, mask_logits_fp32,
                deterministic_flag=deterministic_flag, training=self.training,
            )
            if not self.training or step >= 600:
                routing_weights = self._compute_topk_weights(soft_probs, step)
            elif step < 500:
                routing_weights = soft_probs
            else:
                alpha_hard = (step - 500) / 100.0
                topk_w = self._compute_topk_weights(soft_probs, step)
                routing_weights = (1.0 - alpha_hard) * soft_probs + alpha_hard * topk_w
            hard_choice = routing_weights.argmax(dim=-1)
            f_i = F.one_hot(hard_choice, num_classes=4).float().mean(dim=(0, 1))
            p_i = soft_probs.mean(dim=(0, 1))
            l_bal = 4.0 * torch.sum(f_i * p_i)
        return routing_weights.to(x.dtype), soft_probs, l_bal


class HEPLTransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, n_heads, n_kv_heads, max_seq_len,
                 layer_idx, n_layers, use_gradient_checkpointing=True):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_layers = n_layers
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.norm1 = RMSNorm(dim)
        self.attn = CausalGroupedQueryAttention(dim, n_heads, n_kv_heads, max_seq_len)
        self.norm2 = RMSNorm(dim)
        self.gate = ConditionalSparseGate(dim)
        self.m_real = SwiGLUExpert(dim, hidden_dim)
        self.m_intu_rgat = LocalRelationalGAT(dim, window_size=32, head_dim=64)
        self.m_intu = SwiGLUExpert(dim, hidden_dim)
        self.m_imag = SwiGLUExpert(dim, hidden_dim)
        self.m_rat = SwiGLUExpert(dim, hidden_dim)
        self.cross_manifold_enabled = (layer_idx >= n_layers - 2)
        if self.cross_manifold_enabled:
            self.cross_attn = CrossManifoldAttention(dim, n_heads=4)
        self.proj_real = nn.Linear(dim, dim, bias=False)
        self.proj_intu = nn.Linear(dim, dim, bias=False)
        self.proj_imag = nn.Linear(dim, dim, bias=False)
        self.proj_rat = nn.Linear(dim, dim, bias=False)
        self.last_routing_shares = None
        self.last_act_norms = None

    def _run_manifold(self, fn, h):
        if self.training and self.use_gradient_checkpointing and h.requires_grad:
            return _grad_checkpoint(fn, h, use_reentrant=False)
        return fn(h)

    def _intu_forward(self, h):
        return self.m_intu(self.m_intu_rgat(h))

    def forward(self, x, step=0, deterministic_flag=None):
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        routing_weights, soft_probs, l_bal = self.gate(
            h, step=step, deterministic_flag=deterministic_flag
        )
        out_real = self._run_manifold(self.m_real, h)
        out_intu = self._run_manifold(self._intu_forward, h)
        out_imag = self._run_manifold(self.m_imag, h)
        out_rat = self._run_manifold(self.m_rat, h)
        if self.cross_manifold_enabled and step >= 2000:
            others = torch.stack([out_real, out_intu, out_imag], dim=2)
            out_rat = self.cross_attn(out_rat, others)
        with torch.no_grad():
            self.last_routing_shares = routing_weights.float().mean(dim=(0, 1)).detach()
            act_norms_tensor = torch.stack([
                out_real.float().norm(dim=-1).mean(),
                out_intu.float().norm(dim=-1).mean(),
                out_imag.float().norm(dim=-1).mean(),
                out_rat.float().norm(dim=-1).mean(),
            ])
            self.last_act_norms = {
                "real": act_norms_tensor[0].item(),
                "intu": act_norms_tensor[1].item(),
                "imag": act_norms_tensor[2].item(),
                "rat": act_norms_tensor[3].item(),
            }
        p_real = self.proj_real(out_real)
        p_intu = self.proj_intu(out_intu)
        p_imag = self.proj_imag(out_imag)
        p_rat = self.proj_rat(out_rat)
        stacked_proj = torch.stack([p_real, p_intu, p_imag, p_rat], dim=2)
        h_out = torch.sum(routing_weights.unsqueeze(-1) * stacked_proj, dim=2)
        return x + h_out, soft_probs, l_bal, act_norms_tensor


class XandraHEPL(nn.Module):
    def __init__(self, vocab_size=151646, dim=512, n_layers=8, n_heads=8,
                 n_kv_heads=2, max_seq_len=2048, use_gradient_checkpointing=True,
                 pad_token_id=-100):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.emb_norm = RMSNorm(dim)
        hidden_dim = int(8 * dim / 3)
        self.blocks = nn.ModuleList([
            HEPLTransformerBlock(
                dim=dim, hidden_dim=hidden_dim, n_heads=n_heads,
                n_kv_heads=n_kv_heads, max_seq_len=max_seq_len, layer_idx=idx,
                n_layers=n_layers,
                use_gradient_checkpointing=use_gradient_checkpointing,
            ) for idx in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for blk in self.blocks:
            for proj in [blk.proj_real, blk.proj_intu, blk.proj_imag, blk.proj_rat]:
                nn.init.eye_(proj.weight)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, step=0, deterministic_flag=None,
                target_manifold=None):
        x = self.emb_norm(self.tok_emb(idx))
        total_l_bal = torch.tensor(0.0, device=idx.device, dtype=torch.float32)
        avg_soft_probs = torch.zeros((idx.size(0), idx.size(1), 4),
                                     device=idx.device, dtype=torch.float32)
        per_block_act_norms = []
        for block in self.blocks:
            x, soft_probs, l_bal, blk_norms = block(
                x, step=step, deterministic_flag=deterministic_flag
            )
            total_l_bal = total_l_bal + l_bal
            avg_soft_probs = avg_soft_probs + soft_probs
            per_block_act_norms.append(blk_norms)
        total_l_bal = total_l_bal / self.n_layers
        avg_soft_probs = avg_soft_probs / self.n_layers
        m_real_norm_tensor = torch.stack(per_block_act_norms, dim=0).mean(dim=0)
        x = self.norm(x)
        logits = self.head(x)
        l_sft = None
        l_gate = torch.tensor(0.0, device=idx.device, dtype=torch.float32)
        if targets is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = targets[..., 1:].contiguous()
            l_sft = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1), ignore_index=self.pad_token_id,
            )
        if target_manifold is not None:
            with torch.amp.autocast('cuda', enabled=False):
                seq_gate_probs = avg_soft_probs.mean(dim=1).clamp(min=1e-8)
                l_gate = F.nll_loss(torch.log(seq_gate_probs), target_manifold.long())
        valid_shares = [blk.last_routing_shares for blk in self.blocks
                        if blk.last_routing_shares is not None]
        if valid_shares:
            routing_shares = torch.stack(valid_shares).mean(dim=0).unsqueeze(0)
        else:
            routing_shares = avg_soft_probs.mean(dim=(0, 1)).detach().reshape(1, 4)
        return {
            "logits": logits,
            "hidden_states": x,
            "l_sft": l_sft,
            "l_bal": total_l_bal,
            "l_gate": l_gate,
            "avg_soft_probs": avg_soft_probs,
            "m_real_norm": m_real_norm_tensor[0],
            "routing_shares": routing_shares,
        }


def graft_from_xandra_modern(hepl_model, base_checkpoint_path, sigma=0.001, device="cpu"):
    ckpt = torch.load(base_checkpoint_path, map_location=device, weights_only=False)
    base_state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    clean_base = {}
    for k, v in base_state.items():
        nk = k
        for pref in ("module.", "_orig_mod."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        clean_base[nk] = v
    hepl_state = hepl_model.state_dict()
    copied = 0
    with torch.no_grad():
        for shared_key in ["tok_emb.weight", "emb_norm.weight", "norm.weight", "head.weight"]:
            if shared_key in clean_base and shared_key in hepl_state:
                hepl_state[shared_key].copy_(clean_base[shared_key].to(hepl_state[shared_key].device))
                copied += 1
        for idx in range(hepl_model.n_layers):
            for sub in ["norm1.weight", "norm2.weight", "attn.wq.weight",
                        "attn.wk.weight", "attn.wv.weight", "attn.wo.weight"]:
                src_k = f"blocks.{idx}.{sub}"
                if src_k in clean_base and src_k in hepl_state:
                    hepl_state[src_k].copy_(clean_base[src_k].to(hepl_state[src_k].device))
                    copied += 1
            for w_name in ["w1.weight", "w2.weight", "w3.weight"]:
                src_mlp = f"blocks.{idx}.mlp.{w_name}"
                if src_mlp in clean_base:
                    base_tensor = clean_base[src_mlp]
                    for m_name in ["m_real", "m_intu", "m_imag", "m_rat"]:
                        dst_k = f"blocks.{idx}.{m_name}.{w_name}"
                        if dst_k in hepl_state:
                            dst = hepl_state[dst_k]
                            src = base_tensor.to(dst.device)
                            noise = torch.randn_like(dst) * sigma
                            dst.copy_(src + noise)
                            copied += 1
    hepl_model.load_state_dict(hepl_state)
    print(f"✅ SurgicalWeightGrafter: {copied} موتر (sigma={sigma}).", flush=True)
    return hepl_model


# ══════════════════════════════════════════════════════════════════════════════
# Layer 2 — Meta-Memory B & CDD
# ══════════════════════════════════════════════════════════════════════════════
class PreLNMeanCentering(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):
        with torch.amp.autocast('cuda', enabled=False):
            normed = self.ln(x.float())
            centered = normed - normed.mean(dim=-1, keepdim=True)
            return F.normalize(centered, p=2, dim=-1)


class HierarchicalSlidingAnchors(nn.Module):
    def __init__(self, dim, lambda_core=0.95, lambda_sub=0.70, alpha_r=0.60):
        super().__init__()
        self.dim = dim
        self.lambda_core = lambda_core
        self.lambda_sub = lambda_sub
        self.alpha_r = alpha_r
        self.center_norm = PreLNMeanCentering(dim)

    def compute_anchors(self, token_embeddings, window_size=64):
        with torch.amp.autocast('cuda', enabled=False):
            h = self.center_norm(token_embeddings.float())
            B, T, D = h.shape
            init_len = min(window_size, T)
            r_core = F.normalize(h[:, :init_len, :].mean(dim=1), p=2, dim=-1)
            r_sub = r_core.clone()
            r_t_history = []
            window_means = []
            for start in range(0, T, window_size):
                end = min(start + window_size, T)
                w_k = F.normalize(h[:, start:end, :].mean(dim=1), p=2, dim=-1)
                window_means.append(w_k)
                if start > 0:
                    r_core = F.normalize(
                        self.lambda_core * r_core + (1.0 - self.lambda_core) * w_k,
                        p=2, dim=-1)
                    r_sub = F.normalize(
                        self.lambda_sub * r_sub + (1.0 - self.lambda_sub) * w_k,
                        p=2, dim=-1)
                r_t = F.normalize(self.alpha_r * r_core + (1.0 - self.alpha_r) * r_sub,
                                  p=2, dim=-1)
                r_t_history.append(r_t)
            return {
                "r_core": r_core, "r_sub": r_sub,
                "r_t_seq": torch.stack(r_t_history, dim=1),
                "window_means": torch.stack(window_means, dim=1),
            }


class ContextDispersionDetector(nn.Module):
    def __init__(self, theta_crit=0.40):
        super().__init__()
        self.theta_crit = nn.Parameter(torch.tensor(float(theta_crit)))

    def forward(self, window_means, r_t_seq):
        with torch.amp.autocast('cuda', enabled=False):
            cos_sim = torch.sum(window_means.float() * r_t_seq.float(), dim=-1)
            dispersion = 1.0 - cos_sim
            theta = torch.clamp(self.theta_crit, min=0.15, max=0.85)
            trigger_mask = (dispersion > theta).float()
            excess_dispersion = F.relu(dispersion - theta)
            return {
                "dispersion": dispersion,
                "trigger_mask": trigger_mask,
                "excess_dispersion": excess_dispersion,
                "theta_crit": float(theta.item()),
            }


class OrthogonalRedirectionInjector(nn.Module):
    def __init__(self, dim, n_heads=4, beta_inj=0.25):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.beta_inj = nn.Parameter(torch.tensor(float(beta_inj)))
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def compute_orthogonal_vector(self, r_t, t_k):
        with torch.amp.autocast('cuda', enabled=False):
            r = r_t.float()
            t = F.normalize(t_k.float(), p=2, dim=-1)
            proj = torch.sum(r * t, dim=-1, keepdim=True) * t
            return F.normalize(r - proj, p=2, dim=-1)

    def forward(self, hidden_states, r_t_seq, window_means, trigger_mask, window_size=64):
        B, T, D = hidden_states.shape
        r_inj = self.compute_orthogonal_vector(r_t_seq, window_means)
        gated_inj = r_inj * trigger_mask.unsqueeze(-1).to(r_inj.dtype)
        token_inj = gated_inj.repeat_interleave(window_size, dim=1)[:, :T, :].to(hidden_states.dtype)
        q = self.wq(self.norm_q(hidden_states)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(self.norm_k(token_inj)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(token_inj).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        scale = torch.clamp(self.beta_inj, min=0.05, max=0.60).to(hidden_states.dtype)
        token_gate = trigger_mask.repeat_interleave(window_size, dim=1)[:, :T].unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states + (scale * token_gate * self.wo(attn_out))


class XandraMetaMemoryB(nn.Module):
    def __init__(self, dim=512, n_heads=4, window_size=64,
                 lambda_core=0.95, lambda_sub=0.70, theta_crit=0.40):
        super().__init__()
        self.window_size = window_size
        self.anchors = HierarchicalSlidingAnchors(
            dim=dim, lambda_core=lambda_core, lambda_sub=lambda_sub)
        self.cdd = ContextDispersionDetector(theta_crit=theta_crit)
        self.injector = OrthogonalRedirectionInjector(dim=dim, n_heads=n_heads)

    def forward(self, hidden_states):
        anc = self.anchors.compute_anchors(hidden_states, window_size=self.window_size)
        disp_info = self.cdd(anc["window_means"], anc["r_t_seq"])
        steered_states = self.injector(
            hidden_states=hidden_states, r_t_seq=anc["r_t_seq"],
            window_means=anc["window_means"],
            trigger_mask=disp_info["trigger_mask"], window_size=self.window_size,
        )
        cal_loss = (disp_info["excess_dispersion"].mean()
                    + 0.05 * torch.abs(self.cdd.theta_crit - 0.40))
        return {
            "hidden_states": steered_states,
            "mean_dispersion": float(disp_info["dispersion"].mean().item()),
            "trigger_rate": float(disp_info["trigger_mask"].mean().item()),
            "theta_crit": disp_info["theta_crit"],
            "calibration_loss": cal_loss,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Layer 3 — Lateral Dialectic Referee
# ══════════════════════════════════════════════════════════════════════════════
class ProbeDecoderBlock(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2, bias=False), nn.SiLU(),
            nn.Linear(dim * 2, dim, bias=False),
        )

    def forward(self, x, memory):
        T = x.size(1)
        causal_mask = torch.triu(
            torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        h1 = self.norm1(x)
        # attn_mask صريح فقط — لا is_causal معه
        attn_out, _ = self.self_attn(h1, h1, h1, attn_mask=causal_mask,
                                     need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        cross_out, _ = self.cross_attn(h2, memory, memory, need_weights=False)
        x = x + cross_out
        x = x + self.ffn(self.norm3(x))
        return x


class DialecticProbeGenerator(nn.Module):
    def __init__(self, vocab_size=151646, shared_tok_emb=None,
                 base_dim=512, probe_dim=256, n_layers=2, n_heads=4):
        super().__init__()
        self.probe_dim = probe_dim
        self.tok_emb = shared_tok_emb if shared_tok_emb is not None \
            else nn.Embedding(vocab_size, base_dim)
        self.in_proj = nn.Linear(base_dim, probe_dim, bias=False)
        self.mem_proj = nn.Linear(base_dim, probe_dim, bias=False)
        self.blocks = nn.ModuleList([
            ProbeDecoderBlock(dim=probe_dim, n_heads=n_heads) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(probe_dim)
        self.out_proj = nn.Linear(probe_dim, base_dim, bias=False)
        self.lm_head = nn.Linear(base_dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def trunk(self, probe_input_ids, draft_hidden_states):
        with torch.no_grad():
            emb = self.tok_emb(probe_input_ids)
        x = self.in_proj(emb)
        mem = self.mem_proj(draft_hidden_states)
        for blk in self.blocks:
            x = blk(x, mem)
        return self.out_proj(self.norm(x))

    def forward(self, probe_input_ids, draft_hidden_states, probe_targets=None):
        x = self.trunk(probe_input_ids, draft_hidden_states)
        logits = self.lm_head(x)
        l_probe = torch.tensor(0.0, device=probe_input_ids.device, dtype=torch.float32)
        if probe_targets is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = probe_targets[..., 1:].contiguous()
            l_probe = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1), ignore_index=-100,
            )
        return {"probe_logits": logits, "l_probe": l_probe}


class MarginAntiTemplateLoss(nn.Module):
    def __init__(self, margin=2.0, eta=0.03):
        super().__init__()
        self.margin = margin
        self.eta = eta

    def forward(self, probe_logits, template_probs):
        with torch.amp.autocast('cuda', enabled=False):
            p_phi = F.softmax(probe_logits.float(), dim=-1).mean(dim=(0, 1)).clamp(min=1e-8)
            q_tmpl = template_probs.float().view(-1).clamp(min=1e-8)
            q_tmpl = q_tmpl / q_tmpl.sum()
            kl_div = torch.sum(p_phi * torch.log(p_phi / q_tmpl))
            return self.eta * F.relu(self.margin - kl_div)


class XandraLDRSystem(nn.Module):
    def __init__(self, vocab_size=151646, shared_tok_emb=None,
                 base_dim=512, probe_dim=256, n_layers=2,
                 margin=2.0, eta=0.03, lambda_dial=0.25):
        super().__init__()
        self.lambda_dial = lambda_dial
        self.probe_generator = DialecticProbeGenerator(
            vocab_size=vocab_size, shared_tok_emb=shared_tok_emb,
            base_dim=base_dim, probe_dim=probe_dim, n_layers=n_layers, n_heads=4,
        )
        self.anti_template_loss = MarginAntiTemplateLoss(margin=margin, eta=eta)
        self.register_buffer("template_prior", torch.ones(vocab_size) / vocab_size)

    def update_template_prior(self, generic_token_ids, weight=0.05):
        with torch.no_grad():
            prior = torch.ones_like(self.template_prior)
            for tid in generic_token_ids:
                if 0 <= tid < prior.size(0):
                    prior[tid] += weight * prior.size(0)
            self.template_prior.copy_(prior / prior.sum())

    def compute_stage4_loss(self, probe_input_ids, draft_hidden_states, probe_targets,
                            draft_logits, refined_logits, gold_answer_targets,
                            pad_token_id=-100):
        probe_out = self.probe_generator(
            probe_input_ids=probe_input_ids,
            draft_hidden_states=draft_hidden_states, probe_targets=probe_targets)
        l_probe = probe_out["l_probe"]
        l_anti_templ = self.anti_template_loss(probe_out["probe_logits"], self.template_prior)
        shift_ref = refined_logits[..., :-1, :].contiguous()
        shift_gold = gold_answer_targets[..., 1:].contiguous()
        l_refined_sft = F.cross_entropy(
            shift_ref.view(-1, shift_ref.size(-1)), shift_gold.view(-1),
            ignore_index=pad_token_id)
        with torch.no_grad():
            shift_draft = draft_logits[..., :-1, :].contiguous()
            l_draft_sft = F.cross_entropy(
                shift_draft.view(-1, shift_draft.size(-1)), shift_gold.view(-1),
                ignore_index=pad_token_id)
        l_dialectic = F.relu(l_refined_sft - l_draft_sft + 0.05)
        total_loss = l_refined_sft + l_probe + l_anti_templ + (self.lambda_dial * l_dialectic)
        return {
            "total_loss": total_loss,
            "l_refined_sft": float(l_refined_sft.item()),
            "l_draft_sft": float(l_draft_sft.item()),
            "l_probe": float(l_probe.item()),
            "l_anti_templ": float(l_anti_templ.item()),
            "l_dialectic": float(l_dialectic.item()),
            "dialectic_gain": float((l_draft_sft - l_refined_sft).item()),
        }


# ══════════════════════════════════════════════════════════════════════════════
# الإعدادات والحقن
# ══════════════════════════════════════════════════════════════════════════════
KAGGLE_USERNAME = "__KAGGLE_USERNAME_VALUE__"
INJECTED_HF_TOKEN = "__HF_TOKEN_VALUE__"
INJECTED_HF_REPO = "__HF_REPO_VALUE__"

_PLACEHOLDER_TOK = "__HF_TOKEN_" + "VALUE__"
_PLACEHOLDER_REPO = "__HF_REPO_" + "VALUE__"

_raw_tok = (INJECTED_HF_TOKEN
            if INJECTED_HF_TOKEN not in (_PLACEHOLDER_TOK, "", None)
            else os.environ.get("HF_TOKEN", ""))
HF_TOKEN = str(_raw_tok).strip()

if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        HF_TOKEN = ""

if not HF_TOKEN:
    raise RuntimeError("❌ HF_TOKEN فارغ في كل من الحقن و Kaggle Secrets.")

os.environ["HF_TOKEN"] = HF_TOKEN

HF_REPO = (INJECTED_HF_REPO
           if INJECTED_HF_REPO not in (_PLACEHOLDER_REPO, "", None)
           else os.environ.get("HF_REPO", "smart-force/xandra-training-state"))

SESSION_STARTED_AT = datetime.now(timezone.utc).isoformat()
STARTUP_LOG = []
STARTUP_LOG_CAP = 4000

VOCAB_SIZE = 151646
MODEL_DIM = 512
N_LAYERS = 8
N_HEADS = 8
N_KV_HEADS = 2
MAX_LEN = 512

BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
PREFETCH_BATCHES = 2

# Stage 4 — LDR Alignment (168,000 → 170,000)
# STAGE_TARGET_STEPS = طول المرحلة الجديدة (2,000 خطوة إضافية فقط)
# TCA_TARGET_STEPS   = alias للأجزاء الداخلية التي تقرأ الاسم القديم
STAGE_TARGET_STEPS = 2_000
TCA_TARGET_STEPS   = STAGE_TARGET_STEPS   # compatibility alias
BASE_GLOBAL_STEP   = 168_000              # قاعدة Stage 4 (آخر checkpoint من Stage 3)
WARMUP_STEPS       = 100                   # إحماء حقيقي لأول 100 خطوة من Stage 4
SAVE_EVERY = 2_000
TELEMETRY_EVERY = 250
LATEST_UPDATE_EVERY = 2 * SAVE_EVERY
SAFETY_START_STEP = 1200  # بعد انتهاء انحياز M_real (1000) + هامش

LR_PEAK = 2.0e-5                          # Stage 4: أهدأ من Stage 3 (3e-5 → 2e-5)
LR_WARMUP_START = 1.0e-6
LR_FLOOR = 2.0e-6                          # Stage 4 floor متناسق

ALPHA_L_BAL = 0.01
BETA_L_GATE = 0.05
LAMBDA_CALIB = 0.10
LAMBDA_DIAL = 0.25
LAMBDA_PROBE = 0.15                        # Stage 4: تفعيل خسارة المسبار P_phi
LAMBDA_ANTI = 0.0                          # template_prior موحّد — لا حاجة لـ anti
DIAL_MARGIN = 0.05
LDR_TRAIN_PROBE = True                     # Stage 4: تفعيل تدريب Layer 3 (LDR)

CE_CHUNK_TOKENS = 64
USE_LOSS_CHECKPOINT = True

MODEL_TAG = "XandraTCA_v15_3"               # ثابت — لا يحجب latest.pt@168K
TRAINING_STAGE = "stage4_ldr_alignment"
USE_MIXED_PRECISION = True
USE_GRADIENT_CHECKPOINTING = False

ACCEPT_RESUME_TAGS = {MODEL_TAG}
LEGACY_HEPL_TAGS = {"XandraHEPL_v14_2", "XandraHEPL_v14_1", "XandraHEPL_v14_0"}
QUARANTINE_TAGS = {"XandraTCA_v15_0", "XandraTCA_v15_1", "XandraTCA_v15_2"}

IM_START_ID = 151644
IM_END_ID = 151645
PAD_ID = 151643

ENTROPY_MIN = 0.85
ENTROPY_MAX = 1.45
GINI_MAX = 0.40
DRIFT_MAX = 0.15
M_REAL_NORM_MIN_RATIO = 0.30

PREFLIGHT_SAMPLES = 64
RESP_GUARD_STEPS = 20
MAX_TIME_MINUTES = 570
EMA_ALPHA = 0.3

LOCK_HEARTBEAT_TIMEOUT_MIN = 30
LOCK_LOCKED_AT_TIMEOUT_HOUR = 1
WORKER_ID = f"kaggle-{KAGGLE_USERNAME}"

PRESERVE_FIELDS = ['account_usage', 'system_paused', 'usage_week_id',
                   'disabled_accounts', 'all_accounts_exhausted_alerted']


def log_step(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    STARTUP_LOG.append(line)
    if len(STARTUP_LOG) > STARTUP_LOG_CAP:
        del STARTUP_LOG[:len(STARTUP_LOG) - STARTUP_LOG_CAP]


def _strip_prefix(name):
    out = str(name or "")
    for prefix in ('maestro-', 'kaggle-'):
        if out.startswith(prefix):
            return out[len(prefix):]
    return out


def _is_stale(lock):
    locked_at = lock.get('locked_at')
    last_hb = lock.get('last_heartbeat') or locked_at
    if not locked_at:
        return True
    try:
        lt = datetime.fromisoformat(str(locked_at).replace('Z', '+00:00'))
        ht = datetime.fromisoformat(str(last_hb).replace('Z', '+00:00'))
    except Exception:
        return True
    now = datetime.now(timezone.utc)
    return ((now - ht) > timedelta(minutes=LOCK_HEARTBEAT_TIMEOUT_MIN)
            and (now - lt) > timedelta(hours=LOCK_LOCKED_AT_TIMEOUT_HOUR))


def load_state():
    try:
        path = hf_hub_download(repo_id=HF_REPO, filename="state.json",
                               repo_type="model", token=HF_TOKEN)
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {"current_step": BASE_GLOBAL_STEP, "tca_step": 0,
                "target_steps": BASE_GLOBAL_STEP + TCA_TARGET_STEPS,
                "current_loss": None, "history": [], "best_loss": float('inf'),
                "updated_at": None, "gpu_hours_used": 0,
                "latest_checkpoint_step": 0, "latest_good_step": 0,
                "training_lock": {"is_locked": False}}


def save_state(state_dict, _retries=3):
    last_exc = None
    for attempt in range(_retries):
        try:
            with open("state.json", 'w', encoding='utf-8') as f:
                json.dump(state_dict, f, ensure_ascii=False, indent=2, default=str)
            upload_file(path_or_fileobj="state.json", path_in_repo="state.json",
                        repo_id=HF_REPO, repo_type="model", token=HF_TOKEN)
            return True
        except Exception as e:
            last_exc = e
            if attempt < _retries - 1:
                time.sleep(2 ** attempt)
    log_step(f"⚠️ فشل رفع state.json بعد {_retries} محاولات: {last_exc}")
    return False


def _merge_preserved_fields(state_dict):
    try:
        path = hf_hub_download(repo_id=HF_REPO, filename="state.json",
                               repo_type="model", token=HF_TOKEN)
        with open(path, encoding='utf-8') as f:
            latest = json.load(f)
        for field in PRESERVE_FIELDS:
            if field in latest:
                state_dict[field] = latest[field]
        for uname, udata in latest.get('account_usage', {}).items():
            if udata.get('manually_set'):
                state_dict.setdefault('account_usage', {})[uname] = udata
        for key in ('latest_checkpoint_step', 'latest_good_step'):
            if key in latest:
                state_dict[key] = max(int(state_dict.get(key, 0)), int(latest[key]))
    except Exception as merge_err:
        log_step(f"⚠️ دمج حقول المايسترو (غير حرج): {merge_err}")
    return state_dict


def acquire_lock():
    try:
        state = load_state()
        lock = state.get('training_lock', {})
        if lock.get('is_locked'):
            locked_by = lock.get('locked_by', '') or lock.get('worker_id', '')
            owner = _strip_prefix(locked_by)
            me = _strip_prefix(KAGGLE_USERNAME)
            if owner and owner == me:
                log_step(f"ℹ️ هذا الحساب ({me}) يحمل القفل بالفعل — متابعة")
            elif not _is_stale(lock):
                log_step(f"⛔ القفل نشط (locked_by={locked_by}, "
                         f"hb={lock.get('last_heartbeat')}) — انتظار")
                return False
            else:
                log_step("⚠️ القفل قديم — نستولي عليه")
        now_iso = datetime.now(timezone.utc).isoformat()
        state['training_lock'] = {'is_locked': True, 'locked_at': now_iso,
                                  'locked_by': WORKER_ID, 'worker_id': WORKER_ID,
                                  'last_heartbeat': now_iso,
                                  'last_step': state.get('current_step', 0)}
        save_state(state)
        return True
    except Exception as e:
        log_step(f"⚠️ فشل طلب القفل (غير حرج، نتابع): {e}")
        return True


def release_lock(state_dict, reason="completed"):
    try:
        _merge_preserved_fields(state_dict)
        state_dict['training_lock'] = {
            'is_locked': False, 'locked_at': None, 'locked_by': None,
            'worker_id': None,
            'last_heartbeat': datetime.now(timezone.utc).isoformat(),
            'last_step': state_dict.get('current_step', 0), 'release_reason': reason}
        save_state(state_dict)
    except Exception as e:
        log_step(f"⚠️ فشل تحرير القفل: {e}")


def heartbeat(state_dict, step):
    try:
        lock = state_dict.setdefault('training_lock', {})
        lock['is_locked'] = True
        lock['locked_by'] = WORKER_ID
        lock['worker_id'] = WORKER_ID
        lock['last_heartbeat'] = datetime.now(timezone.utc).isoformat()
        lock['last_step'] = step
        _merge_preserved_fields(state_dict)
        save_state(state_dict)
    except Exception as e:
        log_step(f"⚠️ heartbeat خطأ: {e}")


def setup_device():
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        log_step(f"🎮 GPU: {name} ({vram:.1f} GB) × {n_gpus}")
        return torch.device('cuda'), n_gpus
    log_step("⚠️ لا GPU متاح — التدريب على CPU سيكون بطيئاً جداً")
    return torch.device('cpu'), 0


device, N_GPUS = setup_device()


def load_tokenizer():
    log_step("📖 تحميل Qwen2.5 tokenizer...")
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B", use_fast=True, trust_remote_code=True
    )
    global IM_START_ID, IM_END_ID, PAD_ID
    IM_START_ID = tok.convert_tokens_to_ids("<|im_start|>")
    IM_END_ID = tok.convert_tokens_to_ids("<|im_end|>")
    PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else 151643
    if IM_START_ID is None or IM_END_ID is None:
        raise RuntimeError("❌ توكنات ChatML غير موجودة في قاموس Qwen2.5")
    if max(IM_START_ID, IM_END_ID, PAD_ID) >= VOCAB_SIZE:
        raise RuntimeError("❌ معرّف توكن خاص خارج نطاق VOCAB_SIZE")
    log_step(f"   IM_START={IM_START_ID}, IM_END={IM_END_ID}, PAD={PAD_ID}")
    return tok


# ══════════════════════════════════════════════════════════════════════════════
# البيانات والكوربوس
# ══════════════════════════════════════════════════════════════════════════════
CLEAN_DATASET_REPO = "smart-force/xandra-sft-corpus"
CLEAN_MIXTURE_DIR = "trilingual_sft_28k"
N_CLEAN_FILES = 54
LANGUAGES = ("AR", "EN", "RU")
CATEGORIES = ("knowledge", "dialogue", "translation")
LANG_TARGET = {"AR": 0.40, "EN": 0.35, "RU": 0.25}
CATEGORY_TARGET = {"knowledge": 0.50, "dialogue": 0.30, "translation": 0.20}
MANIFOLD_ROUTING = {"knowledge": (0, 3), "dialogue": (1, 2), "translation": (0, 1)}
LANG_ALIAS = {"AR": "AR", "ARABIC": "AR", "EN": "EN", "ENGLISH": "EN",
              "RU": "RU", "RUSSIAN": "RU", "RUS": "RU"}
CLEAN_RECORDS = []
CLEAN_LANG_CATEGORY_INDEX = {lang: {cat: [] for cat in CATEGORIES} for lang in LANGUAGES}
_CLEAN_TOGGLE = {cat: 0 for cat in CATEGORIES}
_LANG_EMA = dict(LANG_TARGET)
_ASSISTANT_HEADER_IDS = None


def _safe_str(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def init_assistant_header_pattern(tokenizer):
    global _ASSISTANT_HEADER_IDS
    _ASSISTANT_HEADER_IDS = tokenizer.encode("<|im_start|>assistant" + NL,
                                             add_special_tokens=False)
    if not _ASSISTANT_HEADER_IDS:
        raise RuntimeError("❌ نمط assistant header فارغ — الكوربوس ليس ChatML.")
    log_step(f"   نمط assistant header = {_ASSISTANT_HEADER_IDS}")


def build_response_mask(input_ids, attention_mask=None):
    B, T = input_ids.shape
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    header_ids = _ASSISTANT_HEADER_IDS
    if attention_mask is None:
        attention_mask = (input_ids != PAD_ID)
    if header_ids is None:
        return attention_mask.bool()
    header_len = len(header_ids)
    for b in range(B):
        ids = input_ids[b].tolist()
        in_response = False
        t = 0
        while t < T:
            if (not in_response) and ids[t] == IM_START_ID:
                if ids[t:t + header_len] == header_ids:
                    in_response = True
                    t += header_len
                    continue
            if in_response:
                mask[b, t] = True
                if ids[t] == IM_END_ID:
                    in_response = False
            t += 1
    return mask & (input_ids != PAD_ID) & attention_mask.bool()


def load_clean_mixture():
    global CLEAN_RECORDS, CLEAN_LANG_CATEGORY_INDEX
    if CLEAN_RECORDS:
        return
    import pandas as pd
    log_step(f"📥 تحميل Trilingual Mixture — {N_CLEAN_FILES} ملف parquet "
             f"من {CLEAN_DATASET_REPO}/{CLEAN_MIXTURE_DIR}/")
    CLEAN_RECORDS = []
    CLEAN_LANG_CATEGORY_INDEX = {lang: {cat: [] for cat in CATEGORIES} for lang in LANGUAGES}
    skipped = 0
    lang_raw_counter = {}
    for part in range(1, N_CLEAN_FILES + 1):
        candidates = [
            f"{CLEAN_MIXTURE_DIR}/trilingual_sft_28k_part_{part:04d}.parquet",
            f"{CLEAN_MIXTURE_DIR}/part_{part:04d}.parquet",
            f"{CLEAN_MIXTURE_DIR}/mixture_v2_1_part_{part:04d}.parquet",
        ]
        local_pq = None
        last_err = None
        for filename in candidates:
            try:
                local_pq = hf_hub_download(repo_id=CLEAN_DATASET_REPO, filename=filename,
                                           repo_type="dataset", token=HF_TOKEN)
                break
            except Exception as e:
                last_err = e
        if local_pq is None:
            log_step(f"   ⚠️ تخطّي part {part:04d}: {type(last_err).__name__}: {last_err}")
            skipped += 1
            continue
        try:
            df = pd.read_parquet(local_pq)
        except Exception as e:
            log_step(f"   ⚠️ فشل قراءة part {part:04d}: {type(e).__name__}: {e}")
            skipped += 1
            continue
        for _, row in df.iterrows():
            text = _safe_str(row.get("text", ""))
            if not text:
                prompt = _safe_str(row.get("prompt", ""))
                response = _safe_str(row.get("response", ""))
                if prompt or response:
                    text = (prompt + NL + response).strip()
            if len(text) < 20:
                skipped += 1
                continue
            category = _safe_str(row.get("category", "")).lower()
            if category not in CATEGORIES:
                category = "knowledge"
            raw_lang = _safe_str(row.get("language", "")).upper()
            lang = LANG_ALIAS.get(raw_lang, raw_lang)
            if lang not in LANGUAGES:
                lang_raw_counter[raw_lang] = lang_raw_counter.get(raw_lang, 0) + 1
                skipped += 1
                continue
            idx = len(CLEAN_RECORDS)
            CLEAN_RECORDS.append({"text": text, "category": category, "language": lang,
                                  "source": _safe_str(row.get("source", ""))})
            CLEAN_LANG_CATEGORY_INDEX[lang][category].append(idx)
        if part % 10 == 0 or part == N_CLEAN_FILES:
            log_step(f"   📦 part {part:02d}/{N_CLEAN_FILES} — تراكمي {len(CLEAN_RECORDS):,} سجل")
    total = len(CLEAN_RECORDS)
    if total == 0:
        raise RuntimeError("❌ لم يتم تحميل أي سجل من trilingual_sft_28k!")
    log_step(f"✅ Trilingual Mixture جاهز: {total:,} سجل (skipped={skipped:,})")
    empty_cells = []
    for lang in LANGUAGES:
        counts = {c: len(CLEAN_LANG_CATEGORY_INDEX[lang][c]) for c in CATEGORIES}
        log_step(f"   📊 {lang}: " + " | ".join(f"{c}={counts[c]:,}" for c in CATEGORIES)
                 + f"  (مجموع={sum(counts.values()):,})")
        empty_cells += [f"{lang}/{c}={counts[c]}" for c in CATEGORIES if counts[c] < 50]
    if empty_cells:
        log_step(f"⚠️ خلايا ناقصة (<50 سجل): {', '.join(empty_cells)} — إعادة توزيع داخل اللغة")
    if lang_raw_counter:
        log_step(f"⚠️ رموز لغة غير معترف بها (أُسقطت): {lang_raw_counter}")


def get_batch(batch_size=None, max_len=MAX_LEN, tokenizer=None):
    global _CLEAN_TOGGLE, _LANG_EMA
    if batch_size is None:
        batch_size = BATCH_SIZE
    if tokenizer is None:
        raise RuntimeError("get_batch يتطلب tokenizer.")
    if not CLEAN_RECORDS:
        raise RuntimeError("CLEAN_RECORDS فارغ — لم يُحمّل Trilingual Mixture.")
    valid_cells = []
    cell_weights = []
    for lang in LANGUAGES:
        avail = [c for c in CATEGORIES if CLEAN_LANG_CATEGORY_INDEX[lang][c]]
        if not avail:
            continue
        avail_w = sum(CATEGORY_TARGET[c] for c in avail)
        for cat in avail:
            valid_cells.append((lang, cat))
            cell_weights.append(LANG_TARGET[lang] * CATEGORY_TARGET[cat] / avail_w)
    if not valid_cells:
        raise RuntimeError("❌ الكوربوس فارغ أو كل الفهارس فارغة.")
    total_w = sum(cell_weights)
    cell_weights = [w / total_w for w in cell_weights]
    chosen = []
    lang_counts = {lang: 0 for lang in LANGUAGES}
    for _ in range(batch_size):
        ci = random.choices(range(len(valid_cells)), weights=cell_weights, k=1)[0]
        lang, cat = valid_cells[ci]
        chosen.append(random.choice(CLEAN_LANG_CATEGORY_INDEX[lang][cat]))
        lang_counts[lang] += 1
    random.shuffle(chosen)
    input_list = []
    manifold_list = []
    for idx in chosen:
        rec = CLEAN_RECORDS[idx]
        cat = rec["category"]
        pair = MANIFOLD_ROUTING[cat]
        toggle = _CLEAN_TOGGLE[cat]
        manifold_list.append(pair[toggle % 2])
        _CLEAN_TOGGLE[cat] = toggle + 1
        toks = tokenizer(rec["text"], return_tensors='pt', padding='max_length',
                         truncation=True, max_length=max_len
                         )['input_ids'][0].clamp(0, VOCAB_SIZE - 1)
        input_list.append(toks)
    denom = max(sum(lang_counts.values()), 1)
    for lang in LANGUAGES:
        observed = lang_counts[lang] / denom
        _LANG_EMA[lang] = EMA_ALPHA * observed + (1 - EMA_ALPHA) * _LANG_EMA[lang]
    input_ids = torch.stack(input_list)
    return {"input_ids": input_ids,
            "target_manifold": torch.tensor(manifold_list, dtype=torch.long),
            "response_mask": build_response_mask(input_ids)}


def get_lang_distribution_ema():
    return dict(_LANG_EMA)


def compute_response_only_loss(logits, labels, response_mask):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_mask = response_mask[..., 1:].contiguous()
    loss_per_token = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1), reduction='none').view(shift_labels.shape)
    masked = loss_per_token * shift_mask.float()
    return masked.sum() / shift_mask.float().sum().clamp(min=1.0)


def _identity(z):
    return z


def _as1(value, device):
    if isinstance(value, torch.Tensor):
        return value.reshape(1)
    return torch.as_tensor(float(value), device=device, dtype=torch.float32).reshape(1)


def _nll_chunk(logits_fn, h, lab, w):
    lg = logits_fn(h).float()
    logp = torch.log_softmax(lg, dim=-1)
    idx = lab.clamp(min=0).unsqueeze(-1)
    tok = -logp.gather(-1, idx).squeeze(-1)
    return (tok * w).sum()


def _masked_nll_chunked(logits_fn, hidden, labels, mask_f,
                        chunk=CE_CHUNK_TOKENS, need_grad=True):
    T = hidden.size(1)
    total = hidden.new_zeros((), dtype=torch.float32)
    n_tok = mask_f.sum()
    mask_cpu = mask_f.detach().to("cpu")
    use_ckpt = (need_grad and USE_LOSS_CHECKPOINT and torch.is_grad_enabled()
                and hidden.requires_grad)
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        if float(mask_cpu[:, s:e].sum()) == 0.0:
            continue
        h = hidden[:, s:e, :]
        lab = labels[:, s:e]
        w = mask_f[:, s:e]
        if use_ckpt:
            part = _grad_checkpoint(_nll_chunk, logits_fn, h, lab, w, use_reentrant=False)
        else:
            part = _nll_chunk(logits_fn, h, lab, w)
        total = total + part
    return total, n_tok


def _mean_softmax_chunked(head, x, chunk=CE_CHUNK_TOKENS):
    acc = torch.zeros(head.weight.size(0), device=x.device, dtype=torch.float32)
    n = 0
    for s in range(0, x.size(1), chunk):
        e = min(s + chunk, x.size(1))
        lg = head(x[:, s:e, :]).float()
        acc = acc + F.softmax(lg, dim=-1).sum(dim=(0, 1))
        n += x.size(0) * (e - s)
    return (acc / max(n, 1)).clamp(min=1e-8)


def preflight_response_check(tokenizer):
    if not CLEAN_RECORDS:
        raise RuntimeError("❌ preflight: CLEAN_RECORDS فارغ.")
    n = min(PREFLIGHT_SAMPLES, len(CLEAN_RECORDS))
    sample = random.sample(CLEAN_RECORDS, n)
    per_lang = {lang: [0, 0] for lang in LANGUAGES}
    total_resp = 0
    for rec in sample:
        ids = tokenizer(rec["text"], return_tensors='pt', padding='max_length',
                        truncation=True, max_length=MAX_LEN
                        )['input_ids'].clamp(0, VOCAB_SIZE - 1)
        cnt = int(build_response_mask(ids)[:, 1:].sum())
        total_resp += cnt
        per_lang[rec["language"]][0] += cnt
        per_lang[rec["language"]][1] += 1
    if total_resp == 0:
        raise RuntimeError(f"❌ preflight: صفر توكن ردّ في {n} سجل — الكوربوس ليس ChatML.")
    parts = []
    for lang in LANGUAGES:
        tok_n, smp_n = per_lang[lang]
        parts.append(f"{lang}={tok_n / max(smp_n, 1):.1f}")
    log_step(f"✅ preflight ChatML: {total_resp:,} توكن ردّ / {n} سجل "
             f"(متوسط: {' | '.join(parts)})")


# ══════════════════════════════════════════════════════════════════════════════
# XandraTCA
# ══════════════════════════════════════════════════════════════════════════════
class XandraTCA(nn.Module):
    def __init__(self, hepl, memory_b, ldr):
        super().__init__()
        self.hepl = hepl
        self.memory_b = memory_b
        self.ldr = ldr

    def forward(self, input_ids, response_mask=None, step=0,
                target_manifold=None, return_logits=False):
        dev = input_ids.device
        if response_mask is None:
            response_mask = build_response_mask(input_ids.detach().to("cpu")).to(dev)
        labels = input_ids[:, 1:]
        mask_f = response_mask[:, 1:].float()

        # Layer 1 — targets=None يُلغي CE خامساً كاملاً
        hepl_out = self.hepl(input_ids, targets=None, step=step,
                             target_manifold=target_manifold)
        hidden = hepl_out["hidden_states"]  # خارج من hepl.norm بالفعل
        logits_draft = hepl_out.pop("logits")
        with torch.no_grad():
            d_sum, n_tok = _masked_nll_chunked(
                _identity, logits_draft[:, :-1, :], labels, mask_f, need_grad=False)
            draft_nll = d_sum / n_tok.clamp(min=1.0)
        del logits_draft

        # Layer 2 — head مباشرة بلا norm مزدوج
        mem_out = self.memory_b(hidden)
        steered = mem_out["hidden_states"]
        r_sum, _ = _masked_nll_chunked(
            self.hepl.head, steered[:, :-1, :], labels, mask_f, need_grad=True)
        refined_nll = r_sum / n_tok.clamp(min=1.0)

        trig = _as1(mem_out["trigger_rate"], dev).detach()
        disp = _as1(mem_out["mean_dispersion"], dev).detach()
        theta = _as1(mem_out["theta_crit"], dev).detach()
        dial_active = (trig > 0).to(refined_nll.dtype)
        loss_dial = (F.relu(refined_nll - draft_nll.detach()
                            + DIAL_MARGIN).reshape(1) * dial_active)

        gen = self.ldr.probe_generator
        if LDR_TRAIN_PROBE:
            px = gen.trunk(input_ids, hidden.detach())
            p_sum, _ = _masked_nll_chunked(gen.lm_head, px[:, :-1, :], labels,
                                           mask_f, need_grad=True)
            probe_nll = p_sum / n_tok.clamp(min=1.0)
            loss_probe = probe_nll.reshape(1)
        else:
            with torch.no_grad():
                px = gen.trunk(input_ids, hidden.detach())
                p_sum, _ = _masked_nll_chunked(gen.lm_head, px[:, :-1, :], labels,
                                               mask_f, need_grad=False)
                probe_nll = p_sum / n_tok.clamp(min=1.0)
            loss_probe = torch.zeros(1, device=dev, dtype=torch.float32)

        zero = torch.zeros(1, device=dev, dtype=torch.float32)
        if LDR_TRAIN_PROBE and LAMBDA_ANTI > 0:
            p_phi = _mean_softmax_chunked(gen.lm_head, px)
            q = self.ldr.template_prior.float().clamp(min=1e-8)
            q = q / q.sum()
            kl = torch.sum(p_phi * torch.log(p_phi / q))
            atl = self.ldr.anti_template_loss
            loss_anti = (atl.eta * F.relu(atl.margin - kl)).reshape(1)
        else:
            loss_anti = zero

        out = {
            "loss_sft": refined_nll.reshape(1),
            "loss_bal": _as1(hepl_out["l_bal"], dev),
            "loss_gate": _as1(hepl_out["l_gate"], dev),
            "loss_cal": _as1(mem_out["calibration_loss"], dev),
            "loss_dial": loss_dial,
            "loss_probe": loss_probe,
            "loss_anti": loss_anti,
            "n_resp": n_tok.reshape(1).detach(),
            "routing_shares": hepl_out["routing_shares"].detach(),
            "m_real_norm": _as1(hepl_out["m_real_norm"], dev).detach(),
            "mean_dispersion": disp,
            "trigger_rate": trig,
            "theta_crit": theta,
            "dial_active": dial_active.detach().reshape(1),
            "draft_nll": draft_nll.detach().reshape(1),
            "refined_nll": refined_nll.detach().reshape(1),
            "dial_gain": (draft_nll - refined_nll).detach().reshape(1),
            "probe_nll_obs": probe_nll.detach().reshape(1),
            "anti_obs": loss_anti.detach(),
        }
        if return_logits:
            out["logits"] = self.hepl.head(steered)
        return out


def build_tca_model():
    log_step(f"🏗️  بناء XandraTCA (L1+L2+L3) — GC={USE_GRADIENT_CHECKPOINTING} "
             f"| CE_chunk={CE_CHUNK_TOKENS} | loss_ckpt={USE_LOSS_CHECKPOINT}")
    hepl = XandraHEPL(vocab_size=VOCAB_SIZE, dim=MODEL_DIM, n_layers=N_LAYERS,
                      n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, max_seq_len=MAX_LEN,
                      use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING).to(device)
    memory_b = XandraMetaMemoryB(dim=MODEL_DIM, n_heads=4, window_size=64,
                                 lambda_core=0.95, lambda_sub=0.70,
                                 theta_crit=0.40).to(device)
    ldr = XandraLDRSystem(vocab_size=VOCAB_SIZE, shared_tok_emb=hepl.tok_emb,
                          base_dim=MODEL_DIM, probe_dim=256, n_layers=2,
                          margin=2.0, eta=0.03, lambda_dial=LAMBDA_DIAL).to(device)
    model = XandraTCA(hepl, memory_b, ldr)
    n_total = sum(p.numel() for p in model.parameters())
    log_step(f"🧠 XandraTCA الإجمالي الفريد: {n_total:,} معامل ({n_total / 1e6:.1f}M)")
    mode = "TRAIN" if LDR_TRAIN_PROBE else "OBSERVE (لا تدرج إلى L1/L3)"
    log_step(f"🧭 Layer 3 mode={mode} | λ_probe={LAMBDA_PROBE} "
             f"| λ_anti={LAMBDA_ANTI} | λ_dial={LAMBDA_DIAL}")
    if LDR_TRAIN_PROBE:
        log_step("⚠️ lm_head مربوط بـ hepl.tok_emb — تدريب P_phi يضخّ تدرجات في التضمين.")
    if LAMBDA_ANTI > 0:
        log_step("⚠️ template_prior موحّد — أبقِ λ_anti=0 حتى Stage 4.")
    return model


def get_raw_model(model):
    raw = model.module if hasattr(model, 'module') else model
    return raw._orig_mod if hasattr(raw, '_orig_mod') else raw


def _tensor_mean(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _remove_local(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError as e:
        log_step(f"⚠️ تعذّر حذف {path}: {e}")


def apply_surgical_grafting_tca(model):
    log_step("🩺 تنزيل checkpoints/base_150k.pt...")
    base_path = hf_hub_download(repo_id=HF_REPO, filename="checkpoints/base_150k.pt",
                                repo_type="model", token=HF_TOKEN)
    log_step(f"   ✅ base_150k.pt: {os.path.getsize(base_path) / 1e6:.0f} MB")
    before = model.hepl.tok_emb.weight.detach().clone()
    model.hepl = graft_from_xandra_modern(model.hepl, base_path, sigma=0.001, device="cpu")
    delta = float((model.hepl.tok_emb.weight.detach() - before).abs().mean())
    if delta < 1e-8:
        raise RuntimeError("❌ التطعيم لم يغيّر tok_emb — base_150k.pt غير متوافق.")
    n_params = sum(p.numel() for p in model.parameters())
    log_step(f"✅ Surgical Grafting — Δtok_emb={delta:.6f} | "
             f"{n_params:,} معامل ({n_params / 1e6:.1f}M)")
    return model


def verify_m_real_norm_tca(model, tokenizer):
    log_step("🔎 التحقق من M_real_norm و resp_tokens على باتش حقيقي...")
    with torch.no_grad():
        batch = get_batch(batch_size=1, max_len=MAX_LEN, tokenizer=tokenizer)
        out = model(batch["input_ids"].to(device),
                    response_mask=batch["response_mask"].to(device),
                    step=0, target_manifold=batch["target_manifold"].to(device))
    m_val = _tensor_mean(out.get("m_real_norm"))
    n_resp = _tensor_mean(out.get("n_resp"))
    if m_val is None or m_val <= 0.0:
        raise RuntimeError(f"❌ M_real_norm غير صالح: {m_val}")
    log_step(f"   ✅ M_real_norm={m_val:.6f} | resp_tokens={n_resp:.0f} | "
             f"trigger={_tensor_mean(out.get('trigger_rate')):.4f}")


def init_sanity_check_tca(model, tokenizer, dev):
    log_step("🔍 init_sanity_check — forward pass على AR/EN/RU (ChatML)...")
    cases = [("AR", "مرحبا كيف حالك؟", "بخير، شكراً لسؤالك."),
             ("EN", "hi how are you?", "I am doing well, thank you."),
             ("RU", "Привет, как дела?", "Хорошо, спасибо.")]
    model.eval()
    failures = []
    with torch.no_grad():
        for lang, question, answer in cases:
            try:
                text = (f"<|im_start|>user{NL}{question}<|im_end|>{NL}"
                        f"<|im_start|>assistant{NL}{answer}<|im_end|>")
                ids = tokenizer(text, return_tensors='pt')['input_ids']
                mask = build_response_mask(ids)
                out = model(ids.to(dev), response_mask=mask.to(dev),
                            step=0, return_logits=True)
                logits = out.get("logits")
                if logits is None:
                    failures.append(f"{lang}: logits=None")
                    continue
                logit_std = float(logits.std())
                preds = logits.argmax(dim=-1)[0].tolist()
                uniq = len(set(preds))
                rs = out["routing_shares"].detach()
                if rs.ndim > 1:
                    rs = rs.mean(dim=0)
                rs_list = rs.cpu().tolist()
                drift = sum(abs(a - 0.25) for a in rs_list) / 4.0
                n_resp = _tensor_mean(out.get("n_resp")) or 0.0
                log_step(f"   [{lang}] std={logit_std:.4f} | uniq={uniq}/{len(preds)}"
                         f" | resp={n_resp:.0f} | drift={drift:.4f}")
                log_step(f"        shares={[round(x, 4) for x in rs_list]}")
                if logit_std <= 0.5:
                    failures.append(f"{lang}: logits.std={logit_std:.4f} ≤ 0.5")
                if uniq <= 1:
                    failures.append(f"{lang}: unique argmax={uniq} (AAAA mode)")
                if drift > 0.20:
                    log_step(f"   ⚠️ [{lang}] drift={drift:.4f} > 0.20 — top-2 بنيوي، تحذير فقط")
                if n_resp <= 0:
                    failures.append(f"{lang}: resp_tokens=0 — قناع ChatML فشل")
            except Exception as e:
                failures.append(f"{lang}: {type(e).__name__}: {e}")
    model.train()
    if failures:
        err = "init_sanity_check failed:" + NL + "- " + (NL + "- ").join(failures)
        log_step(f"❌ {err}")
        raise RuntimeError(err)
    log_step("✅ init_sanity_check PASSED")


def compute_gate_metrics(routing_shares):
    s = routing_shares.detach().cpu().tolist()
    entropy = -sum(p * math.log(p + 1e-8) for p in s)
    sorted_s = sorted(s)
    n = len(sorted_s)
    total = sum(sorted_s)
    if total < 1e-8:
        gini = 0.0
    else:
        weighted = sum((i + 1) * v for i, v in enumerate(sorted_s))
        gini = (2 * weighted - (n + 1) * total) / (n * total)
    target = torch.tensor([0.25, 0.25, 0.25, 0.25])
    drift = float((routing_shares.detach().cpu() - target).abs().mean())
    return {"entropy": round(entropy, 4), "gini": round(gini, 4),
            "drift": round(drift, 4),
            "shares": {k: round(v, 4) for k, v in
                       zip(["M_real", "M_intu", "M_imag", "M_rat"], s)}}


def check_safety_violation(metrics, step):
    violations = []
    if not (ENTROPY_MIN <= metrics["entropy"] <= ENTROPY_MAX):
        violations.append(f"entropy={metrics['entropy']:.4f} خارج "
                          f"[{ENTROPY_MIN}, {ENTROPY_MAX}]")
    if metrics["gini"] >= GINI_MAX:
        violations.append(f"gini={metrics['gini']:.4f} ≥ {GINI_MAX}")
    if metrics["drift"] >= DRIFT_MAX:
        violations.append(f"drift={metrics['drift']:.4f} ≥ {DRIFT_MAX}")
    if violations:
        return True, f"step {step}: " + " | ".join(violations)
    return False, ""


def build_optimizer(model):
    # Stage 4: مجموعتا تعلم — حماية tok_emb المشترك مع lm_head/LDR/MemoryB
    # tok_emb يُدرَّب بمعدل 0.1× (أهدأ بـ 10×) لمنع انزياح التضمين المشترك.
    tok_emb_params = list(model.hepl.tok_emb.parameters())
    tok_emb_ids = {id(p) for p in tok_emb_params}
    other_params = [p for p in model.parameters() if id(p) not in tok_emb_ids]
    log_step(f"🧹 AdamW Stage 4 — LR peak={LR_PEAK} | "
             f"tok_emb group (n={len(tok_emb_params)}) × 0.1 = {LR_PEAK*0.1:.2e} | "
             f"main group (n={len(other_params)}) @ {LR_PEAK:.2e}")
    param_groups = [
        {"params": other_params,   "lr": LR_WARMUP_START,        "weight_decay": 0.01},
        {"params": tok_emb_params, "lr": LR_WARMUP_START * 0.1,  "weight_decay": 0.01},
    ]
    return torch.optim.AdamW(param_groups, lr=LR_WARMUP_START,
                             betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)


def warmup_lr_schedule(tca_step):
    relative = int(tca_step)
    if relative < 0:
        return LR_WARMUP_START
    if relative < WARMUP_STEPS:
        prog = relative / max(WARMUP_STEPS, 1)
        return LR_WARMUP_START + (LR_PEAK - LR_WARMUP_START) * prog
    cos_p = (relative - WARMUP_STEPS) / max(TCA_TARGET_STEPS - WARMUP_STEPS, 1)
    cos_f = 0.5 * (1.0 + math.cos(math.pi * min(cos_p, 1.0)))
    return LR_FLOOR + (LR_PEAK - LR_FLOOR) * cos_f


def _ckpt_payload(model, optimizer, tca_step, base_global_step, loss, reason=None):
    raw = get_raw_model(model)
    global_step = int(base_global_step) + int(tca_step)
    payload = {
        "model_state": raw.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": global_step,
        "tca_step": int(tca_step),
        "base_global_step": int(base_global_step),
        "loss": float(loss),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model": MODEL_TAG, "training_stage": TRAINING_STAGE,
            "batch_size": BATCH_SIZE, "grad_accum_steps": GRAD_ACCUM_STEPS,
            "max_len": MAX_LEN, "mixed_precision": USE_MIXED_PRECISION,
            "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
            "ce_chunk_tokens": CE_CHUNK_TOKENS, "loss_checkpoint": USE_LOSS_CHECKPOINT,
            "params": sum(p.numel() for p in raw.parameters()),
            "dim": MODEL_DIM, "n_layers": N_LAYERS,
            "n_heads": N_HEADS, "n_kv_heads": N_KV_HEADS,
            "tca_target_steps": TCA_TARGET_STEPS, "warmup_steps": WARMUP_STEPS,
            "lr_peak": LR_PEAK, "lr_floor": LR_FLOOR,
            "lambda_cal": LAMBDA_CALIB, "lambda_dial": LAMBDA_DIAL,
            "lambda_probe": LAMBDA_PROBE, "lambda_anti": LAMBDA_ANTI,
            "ldr_train_probe": LDR_TRAIN_PROBE,
        },
    }
    if reason:
        payload["reason"] = reason
    return payload


def _upload_ckpt(payload, filename, local):
    torch.save(payload, local)
    upload_file(path_or_fileobj=local, path_in_repo=f"checkpoints/{filename}",
                repo_id=HF_REPO, repo_type="model", token=HF_TOKEN)


def save_checkpoint(model, optimizer, tca_step, base_global_step, loss, state, tag="latest"):
    try:
        payload = _ckpt_payload(model, optimizer, tca_step, base_global_step, loss)
        global_step = payload["step"]
        local = f"{tag}.pt"
        _upload_ckpt(payload, f"{tag}.pt", local)
        log_step(f"💾 checkpoints/{tag}.pt @ global {global_step} "
                 f"(tca={tca_step}, loss={loss:.4f})")
        if tag == "latest":
            state["latest_checkpoint_step"] = max(
                int(state.get("latest_checkpoint_step", 0)), global_step)
            _remove_local(local)
        else:
            _remove_local(local)
            due = (tca_step % LATEST_UPDATE_EVERY == 0) or (tca_step >= TCA_TARGET_STEPS)
            prev = int(state.get("latest_checkpoint_step", 0))
            if due and global_step > prev:
                _upload_ckpt(payload, "latest.pt", "latest.pt")
                state["latest_checkpoint_step"] = global_step
                _remove_local("latest.pt")
                good_due = (tca_step % (2 * LATEST_UPDATE_EVERY) == 0
                            or tca_step >= TCA_TARGET_STEPS)
                if good_due:
                    _upload_ckpt(payload, "latest_good.pt", "latest_good.pt")
                    state["latest_good_step"] = global_step
                    _remove_local("latest_good.pt")
                    log_step(f"🛡️ latest_good.pt @ global {global_step}")
            elif due:
                log_step(f"🛡️ تخطّي latest.pt (global {global_step} ≤ {prev})")
        state["current_step"] = global_step
        state["tca_step"] = int(tca_step)
        state["base_global_step"] = int(base_global_step)
        state["target_steps"] = int(base_global_step) + TCA_TARGET_STEPS
        state["current_loss"] = float(loss)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_state(state)
    except Exception as e:
        log_step(f"⚠️ فشل حفظ checkpoint ({tag}): {type(e).__name__}: {e}")


def emergency_checkpoint(model, optimizer, tca_step, base_global_step, reason, state=None):
    try:
        loss = state.get("current_loss", 0.0) if state else 0.0
        payload = _ckpt_payload(model, optimizer, tca_step, base_global_step,
                                loss or 0.0, reason=reason)
        global_step = payload["step"]
        local = f"emergency_step_{global_step}.pt"
        _upload_ckpt(payload, f"emergency_step_{global_step}.pt", local)
        log_step(f"🆘 emergency_step_{global_step}.pt — السبب: {reason}")
        prev = int(state.get("latest_checkpoint_step", 0)) if state else 0
        if global_step > prev:
            _upload_ckpt(payload, "latest.pt", "latest.pt")
            _remove_local("latest.pt")
            if state is not None:
                state["latest_checkpoint_step"] = global_step
            log_step(f"💾 latest.pt من emergency @ {global_step} (> {prev})")
        else:
            log_step(f"🛡️ latest.pt لم يُدهس ({global_step} ≤ {prev})")
        if state is not None:
            state["current_step"] = global_step
            state["tca_step"] = int(tca_step)
            state["base_global_step"] = int(base_global_step)
            state["last_crash_reason"] = reason
            state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state(state)
        _remove_local(local)
    except Exception as e:
        log_step(f"🆘 فشل emergency checkpoint: {type(e).__name__}: {e}")


def wrap_data_parallel(model):
    global BATCH_SIZE
    if isinstance(model, nn.DataParallel):
        log_step("ℹ️ DataParallel مُفعّل مسبقاً — لا ازدواج")
        return model
    if N_GPUS > 1:
        model = nn.DataParallel(model)
        BATCH_SIZE = BATCH_SIZE * N_GPUS
        log_step(f"🚀 DataParallel على {N_GPUS} GPUs — BATCH_SIZE → {BATCH_SIZE}")
    else:
        log_step("   بطاقة GPU واحدة — لا حاجة لـ DataParallel")
    return model


def _load_remote_ckpt(filename):
    try:
        path = hf_hub_download(repo_id=HF_REPO, filename=f"checkpoints/{filename}",
                               repo_type="model", token=HF_TOKEN)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        tag = str(ckpt.get("config", {}).get("model", "") or "")
        global_step = int(ckpt.get("step", 0))
        tca_step = int(ckpt.get("tca_step", -1))
        base_global_step = int(ckpt.get("base_global_step", global_step - max(tca_step, 0)))
        return ckpt, global_step, tag, tca_step, base_global_step
    except Exception as e:
        log_step(f"   ℹ️ {filename} غير متاح: {type(e).__name__}")
        return None, 0, "", -1, 0


def _strip_sd_prefixes(sd):
    clean = {}
    for k, v in sd.items():
        nk = k
        for pref in ("module.", "_orig_mod."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        clean[nk] = v
    return clean


def _classify_ckpt(tag, clean_sd):
    if tag in ACCEPT_RESUME_TAGS:
        return "full"
    if tag in LEGACY_HEPL_TAGS:
        return "legacy"
    if tag in QUARANTINE_TAGS:
        return "reject"
    has_tca = any(k.startswith(("memory_b.", "ldr.")) for k in clean_sd)
    if not has_tca and "tok_emb.weight" in clean_sd:
        return "legacy"
    return "reject"


def _extract_hepl_sd(clean_sd):
    if any(k.startswith("hepl.") for k in clean_sd):
        return {k[5:]: v for k, v in clean_sd.items() if k.startswith("hepl.")}
    return {k: v for k, v in clean_sd.items()
            if not k.startswith(("memory_b.", "ldr."))}


def initialize_model_and_optimizer(tokenizer, state):
    model = build_tca_model()
    for fname in ("latest.pt", "latest_good.pt"):
        ckpt, ck_global, tag, ck_tca, ck_base = _load_remote_ckpt(fname)
        if ckpt is None:
            continue
        clean_sd = _strip_sd_prefixes(ckpt.get("model_state", {}))
        kind = _classify_ckpt(tag, clean_sd)
        if kind == "reject":
            log_step(f"🚫 {fname} وسم={tag!r} محجور/مجهول — تخطّي")
            continue
        if kind == "full":
            if ck_tca < 0:
                log_step(f"🚫 {fname} v15_3 بلا tca_step — تخطّي")
                continue
            if ck_base + ck_tca != ck_global:
                ck_base = ck_global - ck_tca
            if ck_tca >= TCA_TARGET_STEPS:
                # ── Stage 4 entry: Stage 3 مكتمل في latest.pt — لا نخرج، نبدأ مرحلة جديدة ──
                if TRAINING_STAGE == "stage4_ldr_alignment":
                    log_step(f"🔄 Stage 3 مكتمل @ tca={ck_tca:,} (global={ck_global:,})")
                    log_step(f"   Stage 4: إعادة ضبط tca_step=0، base={ck_global:,}، "
                             f"تصفير optimizer_state لإحماء جديد (WARMUP={WARMUP_STEPS})")
                    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
                    if "hepl.tok_emb.weight" in missing:
                        raise RuntimeError("❌ hepl.tok_emb.weight مفقود في checkpoint كامل")
                    if any(k.startswith(("memory_b.", "ldr.")) for k in missing):
                        raise RuntimeError("❌ checkpoint v15_3 ناقص Layer 2/3")
                    log_step(f"   ✅ TCA كامل محمّل (missing={len(missing)}, "
                             f"unexpected={len(unexpected)})")
                    optimizer = build_optimizer(model)   # ← optimizer طازج (لا load_state_dict)
                    state["graft_applied"] = False
                    state["resume_source"] = f"checkpoints/{fname}"
                    state["resume_tag"] = tag
                    state["latest_checkpoint_step"] = max(
                        int(state.get("latest_checkpoint_step", 0)), ck_global)
                    # ← tca_step=0 + base=ck_global(168,000) ⇒ global يبدأ من 168,000
                    return model, optimizer, 0, ck_global
                # ── (سلوك Stage 3 الأصلي يبقى لغير stage4) ──
                log_step(f"✅ TCA مكتمل عند tca={ck_tca:,} (global={ck_global:,})")
                release_lock(state, reason="already_completed")
                os._exit(0)
            log_step(f"🔄 استئناف {fname} — tca={ck_tca:,}, base={ck_base:,}, tag={tag}")
            missing, unexpected = model.load_state_dict(clean_sd, strict=False)
            if "hepl.tok_emb.weight" in missing:
                raise RuntimeError("❌ hepl.tok_emb.weight مفقود في checkpoint كامل")
            if any(k.startswith(("memory_b.", "ldr.")) for k in missing):
                raise RuntimeError("❌ checkpoint v15_3 ناقص Layer 2/3")
            log_step(f"   ✅ TCA كامل (missing={len(missing)}, unexpected={len(unexpected)})")
            optimizer = build_optimizer(model)
            if "optimizer_state" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                    log_step("   ✅ optimizer_state مُحمّل")
                except Exception as e:
                    log_step(f"   ⚠️ فشل optimizer_state: {e} — زخوم جديدة")
            state["graft_applied"] = False
            state["resume_source"] = f"checkpoints/{fname}"
            state["resume_tag"] = tag
            state["latest_checkpoint_step"] = max(
                int(state.get("latest_checkpoint_step", 0)), ck_global)
            return model, optimizer, ck_tca, ck_base
        if ck_global < BASE_GLOBAL_STEP:
            log_step(f"   ℹ️ {fname} legacy @ {ck_global:,} < {BASE_GLOBAL_STEP:,} — تخطّي")
            continue
        hepl_sd = _extract_hepl_sd(clean_sd)
        missing, unexpected = model.hepl.load_state_dict(hepl_sd, strict=False)
        if not hepl_sd or "tok_emb.weight" in missing:
            raise RuntimeError("❌ فشل تحميل عمود HEPL من v14.x")
        log_step(f"   ✅ HEPL v14.x ({len(hepl_sd)} موتر, missing={len(missing)})")
        log_step("   🆕 Layer 2/3 من الصفر — tca_step=0 + warmup حقيقي")
        optimizer = build_optimizer(model)
        state["graft_applied"] = False
        state["resume_source"] = f"checkpoints/{fname}"
        state["resume_tag"] = tag
        state["latest_checkpoint_step"] = max(
            int(state.get("latest_checkpoint_step", 0)), ck_global)
        return model, optimizer, 0, ck_global
    log_step("🩺 لا checkpoint صالح — البدء من base_150k.pt مع Surgical Grafting")
    model = apply_surgical_grafting_tca(model)
    verify_m_real_norm_tca(model, tokenizer)
    optimizer = build_optimizer(model)
    state["graft_applied"] = True
    state["graft_at"] = datetime.now(timezone.utc).isoformat()
    state["graft_source"] = "checkpoints/base_150k.pt"
    return model, optimizer, 0, BASE_GLOBAL_STEP


def training_loop(model, optimizer, tokenizer, state, tca_step, base_global_step):
    step = int(tca_step)
    base_global_step = int(base_global_step)
    log_step("═" * 70)
    log_step(f"🚀 v15.3.1-final — TCA {step:,} → {TCA_TARGET_STEPS:,} | "
             f"global {base_global_step + step:,} → {base_global_step + TCA_TARGET_STEPS:,}")
    log_step(f"   BATCH={BATCH_SIZE} × ACCUM={GRAD_ACCUM_STEPS} = "
             f"eff.batch {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    log_step(f"   LR {LR_WARMUP_START} → {LR_PEAK} ({WARMUP_STEPS} خطوة) → {LR_FLOOR}")
    log_step("   Loss = (sft + 0.01·bal + 0.05·gate + 0.10·cal + 0.25·dial_gated"
             " + λ_probe·probe + λ_anti·anti) / ACCUM")
    log_step(f"   Safety monitor يبدأ عند tca_step={SAFETY_START_STEP}")
    log_step("═" * 70)
    start_time = time.time()
    import threading
    import queue as queue_mod

    class BatchPrefetcher:
        def __init__(self, batch_size, max_len, prefetch_count=2):
            self.batch_size = batch_size
            self.max_len = max_len
            self.queue = queue_mod.Queue(maxsize=prefetch_count)
            self.stop_flag = False
            self.worker_thread = None

        def _background_loader(self):
            while not self.stop_flag:
                try:
                    self.queue.put(get_batch(self.batch_size, self.max_len, tokenizer),
                                   timeout=30)
                except Exception as e:
                    log_step(f"⚠️ prefetcher: {type(e).__name__}: {e}")
                    time.sleep(1)

        def start(self):
            self.worker_thread = threading.Thread(target=self._background_loader, daemon=True)
            self.worker_thread.start()

        def get(self):
            return self.queue.get(timeout=120)

        def stop(self):
            self.stop_flag = True

    def _f(v, p=4):
        return f"{v:.{p}f}" if v is not None else "n/a"

    def _ema(key, tensor):
        v = tensor.detach().float()
        v = v.mean(dim=0) if v.ndim > 1 else v.mean()
        prev = ema.get(key)
        ema[key] = v if prev is None else EMA_ALPHA * v + (1 - EMA_ALPHA) * prev

    prefetcher = BatchPrefetcher(BATCH_SIZE, MAX_LEN, PREFETCH_BATCHES)
    prefetcher.start()
    amp_enabled = USE_MIXED_PRECISION and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    optimizer.zero_grad(set_to_none=True)
    ema = {}
    m_real_baseline = None
    last_telemetry_step = step
    last_out = {}
    running_loss = 0.0
    resp_total = 0.0
    guard_steps = 0
    crash_reason = None
    emergency_done = False

    def _emergency(reason):
        nonlocal emergency_done
        if not emergency_done:
            emergency_checkpoint(model, optimizer, step, base_global_step, reason, state=state)
            emergency_done = True

    try:
        while step < TCA_TARGET_STEPS:
            if (time.time() - start_time) / 60 >= MAX_TIME_MINUTES:
                log_step(f"⏰ الحد الزمني {MAX_TIME_MINUTES} دقيقة — إنهاء نظيف")
                crash_reason = "time_limit"
                break
            current_lr = warmup_lr_schedule(step)
            # Stage 4: مجموعتان — tok_emb يأخذ 0.1× من LR الأساسي
            optimizer.param_groups[0]['lr'] = current_lr
            if len(optimizer.param_groups) > 1:
                optimizer.param_groups[1]['lr'] = current_lr * 0.1
            accum_loss = 0.0
            resp_acc = None
            for _micro in range(GRAD_ACCUM_STEPS):
                raw = prefetcher.get()
                ids = raw["input_ids"].to(device, non_blocking=True)
                mask = raw["response_mask"].to(device, non_blocking=True)
                tm = raw["target_manifold"].to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=amp_enabled, dtype=torch.float16):
                    out = model(ids, response_mask=mask, step=step, target_manifold=tm)
                last_out = out
                loss = (out["loss_sft"].mean()
                        + ALPHA_L_BAL * out["loss_bal"].mean()
                        + BETA_L_GATE * out["loss_gate"].mean()
                        + LAMBDA_CALIB * out["loss_cal"].mean()
                        + LAMBDA_DIAL * out["loss_dial"].mean()
                        + (LAMBDA_PROBE if step >= WARMUP_STEPS else 0.0) \
                            * out["loss_probe"].mean()
                        + LAMBDA_ANTI * out["loss_anti"].mean()) / GRAD_ACCUM_STEPS
                if not torch.isfinite(loss):
                    _emergency("non_finite_loss")
                    raise RuntimeError(f"non_finite_loss @ tca {step}")
                scaler.scale(loss).backward()
                accum_loss += float(loss.detach())
                nr = out["n_resp"].detach().sum()
                resp_acc = nr if resp_acc is None else resp_acc + nr
                for k in ("routing_shares", "m_real_norm", "mean_dispersion",
                          "trigger_rate", "dial_active"):
                    _ema(k, out[k])
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running_loss = accum_loss
            step_resp = float(resp_acc) if resp_acc is not None else 0.0
            resp_total += step_resp
            guard_steps += 1
            if guard_steps == RESP_GUARD_STEPS and resp_total <= 0.0:
                _emergency("zero_response_tokens")
                raise RuntimeError(f"❌ صفر توكن ردّ خلال أول {RESP_GUARD_STEPS} خطوة")
            if "m_real_norm" in ema:
                mr = float(ema["m_real_norm"])
                if m_real_baseline is None:
                    m_real_baseline = mr
                    log_step(f"[KillSwitch] baseline M_real_norm={mr:.6f}")
                elif mr / max(m_real_baseline, 1e-8) < M_REAL_NORM_MIN_RATIO:
                    log_step(f"🛑 [KillSwitch] M_real ratio="
                             f"{mr / max(m_real_baseline, 1e-8):.4f} @ tca {step}")
                    _emergency("m_real_kill_switch")
                    crash_reason = "m_real_kill_switch"
                    break
            # v15.3.1-final: المراقبة تبدأ بعد SAFETY_START_STEP
            if "routing_shares" in ema and step >= SAFETY_START_STEP:
                bad, msg = check_safety_violation(
                    compute_gate_metrics(ema["routing_shares"]), step)
                if bad:
                    log_step(f"🛑 [SAFETY] {msg}")
                    _emergency("safety_monitor")
                    crash_reason = "safety_monitor"
                    break
            if step - last_telemetry_step >= TELEMETRY_EVERY:
                lo = lambda k: _tensor_mean(last_out.get(k))
                ge = lambda k: float(ema[k]) if k in ema else None
                global_step = base_global_step + step
                log_step(f"[TEL] tca={step:,} global={global_step:,} | "
                         f"loss={running_loss:.4f} | lr={current_lr:.8f} | "
                         f"sft={_f(lo('loss_sft'))} | bal={_f(lo('loss_bal'))} | "
                         f"gate={_f(lo('loss_gate'))} | cal={_f(lo('loss_cal'))} | "
                         f"resp/step={step_resp:.0f}")
                if "routing_shares" in ema:
                    m = compute_gate_metrics(ema["routing_shares"])
                    log_step(f"   entropy={m['entropy']:.4f} | gini={m['gini']:.4f}"
                             f" | drift={m['drift']:.4f} | shares={m['shares']}")
                log_step(f"   [L2] disp={_f(ge('mean_dispersion'))} | "
                         f"trig={_f(ge('trigger_rate'))} | theta={_f(lo('theta_crit'))} | "
                         f"M_real={_f(ge('m_real_norm'), 6)}")
                log_step(f"   [L3] dial={_f(lo('loss_dial'))} | "
                         f"active={_f(ge('dial_active'))} | gain={_f(lo('dial_gain'))} | "
                         f"probe_nll={_f(lo('probe_nll_obs'))} | anti={_f(lo('anti_obs'))}")
                lang = get_lang_distribution_ema()
                log_step("   [LANG] " + " ".join(
                    f"{l}={lang[l] * 100:.1f}%" for l in LANGUAGES)
                    + "  (target AR40/EN35/RU25)")
                state["current_step"] = global_step
                state["tca_step"] = step
                state["base_global_step"] = base_global_step
                heartbeat(state, global_step)
                last_telemetry_step = step
            if step % SAVE_EVERY == 0 and step > 0:
                save_checkpoint(model, optimizer, step, base_global_step, running_loss,
                                state, tag=f"step_{base_global_step + step}")
        if step >= TCA_TARGET_STEPS:
            if step % SAVE_EVERY != 0:
                save_checkpoint(model, optimizer, step, base_global_step, running_loss,
                                state, tag=f"step_{base_global_step + step}")
            log_step(f"✅ اكتمل TCA حتى tca={step:,} (global={base_global_step + step:,})")
        else:
            log_step(f"⏹️ توقف مبكر @ tca={step:,} — السبب: {crash_reason or 'unknown'}")
            if crash_reason == "time_limit":
                save_checkpoint(model, optimizer, step, base_global_step, running_loss,
                                state, tag="latest")
    except Exception as e:
        if crash_reason is None:
            crash_reason = f"exception:{type(e).__name__}"
        log_step(f"❌ استثناء في training_loop: {type(e).__name__}: {e}")
        log_step(traceback.format_exc())
        _emergency(crash_reason)
        raise
    else:
        if crash_reason:
            state["last_crash_reason"] = crash_reason
            state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
            save_state(state)
    finally:
        prefetcher.stop()
        log_step("🛑 Prefetcher stopped")


def main():
    log_step("=" * 70)
    log_step("Xandra Hope — xandra_worker.py v15.3.1-final (TCA Self-Contained)")
    log_step(f"Worker: {WORKER_ID} | Session: {SESSION_STARTED_AT}")
    log_step("=" * 70)
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    state = load_state()
    if not acquire_lock():
        log_step("⛔ لم يتم الحصول على القفل — إنهاء العامل.")
        os._exit(0)
    try:
        tokenizer = load_tokenizer()
        init_assistant_header_pattern(tokenizer)
        load_clean_mixture()
        preflight_response_check(tokenizer)
        model, optimizer, tca_step, base_global_step = initialize_model_and_optimizer(
            tokenizer, state)
        init_sanity_check_tca(model, tokenizer, device)
        model = wrap_data_parallel(model)
        state["current_step"] = base_global_step + tca_step
        state["tca_step"] = tca_step
        state["base_global_step"] = base_global_step
        state["target_steps"] = base_global_step + TCA_TARGET_STEPS
        state["worker_version"] = MODEL_TAG
        save_state(state)
        training_loop(model, optimizer, tokenizer, state, tca_step, base_global_step)
    except Exception as e:
        log_step(f"❌ خطأ فادح: {type(e).__name__}: {e}")
        log_step(traceback.format_exc())
        state["last_crash_reason"] = f"crash:{type(e).__name__}"
        state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
        release_lock(state, reason=f"crash:{type(e).__name__}")
        os._exit(0)
    release_lock(state, reason="completed")
    log_step("🏁 انتهى العامل — os._exit(0)")
    os._exit(0)


if __name__ == "__main__":
    main()