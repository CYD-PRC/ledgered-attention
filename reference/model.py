"""Ledgered Attention — 参考实现（PyTorch，可选依赖）。

与 Lean 工程 `LedgeredAttention/` 的对应关系：

    Lean 定义                         本文件
    ----------------------------------------------------------------
    attn q k (A_ij = q_i k_j)         CausalSelfAttention（静态只读账本，线性化点积注意力）
    ledgerScalar / ledgerBlock        DynamicLedger（动态可写账本，K 个寄存器）
    ledgerFixedPoint                  Gated replace：s_t = (1-g)⊙s_{t-1} + g⊙Δ_t（稳态即 Schur 消去）
    IsReciprocal / defect             defect(T) = T12 - T21（2×2 通道抽象，见 numeric_check.py）

架构（双账本）：

  * 静态账本（immutable）：标准因果注意力的 KV，保留精确 token 级召回；
  * 动态账本（writable）：K 个寄存器，content-addressed 读 + 门控替换写（erase-before-write）；
  * 每个寄存器记录 owner token id（provenance），用于 exp3 的审计干预实验；
  * 深度固定，状态沿序列时间递推（本参考实现用逐 token 循环，便于核对语义；
    正式训练可改 chunk-parallel scan）。

注意：本文件依赖 `torch`（本机 2026-12-19 起已装 torch 2.16.0+cpu，可 CPU 运行；
四个实验脚本已做过 1–2 步 smoke test，正式实验尚未运行）。纯数学核对见
`reference/numeric_check.py`（纯标准库，可直接运行）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LAConfig:
    vocab_size: int = 64        # 输入 token 词表大小
    n_classes: int = 0          # 输出类别数（0 表示等于 vocab_size）
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 4
    n_registers: int = 16       # 动态账本寄存器数 K
    mlp_mult: int = 4
    dropout: float = 0.0
    norm: str = "layernorm"    # "layernorm"（默认）| "rms"（无参数 RMSNorm）| "none"（恒等，消融用）
    write_input: str = "pre_read"      # "pre_read": 写用读出前 h；"post_read": 写用读出后的 LN(x+read)
    write_controller: str = "linear"   # "linear": 单层线性头；"mlp": GELU 隐层(hidden=mlp_mult*D)+三头
    cand_bounds: str = "tanh"          # "tanh": Δ∈(-1,1)（默认）；"sigmoid": Δ∈(0,1) 非负，对齐单步障碍定理

    @property
    def out_dim(self) -> int:
        return self.n_classes or self.vocab_size


class RMSNormNoAffine(nn.Module):
    """无参数 RMSNorm：x / sqrt(mean(x^2) + eps)，用于 LayerNorm 消融。"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def _make_norm(dim: int, kind: str) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim)
    if kind == "rms":
        return RMSNormNoAffine(dim)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm: {kind!r}")


class LedgeredLayer(nn.Module):
    """一层「静态账本 attention + 动态账本读写」块。"""

    def __init__(self, cfg: LAConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.ln1 = _make_norm(D, cfg.norm)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        # 动态账本的读 / 写映射
        self.w_read = nn.Linear(D, D)                    # 读出地址查询
        if cfg.write_controller == "linear":
            self.w_addr = nn.Linear(D, cfg.n_registers)  # 写到哪个寄存器
            self.w_gate = nn.Linear(D, D)                # 门控替换的写门 g
            self.w_val = nn.Linear(D, D)                 # 写入候选 Δ
        elif cfg.write_controller == "mlp":
            hid = cfg.mlp_mult * D
            self.w_hidden = nn.Linear(D, hid)
            self.w_addr = nn.Linear(hid, cfg.n_registers)
            self.w_gate = nn.Linear(hid, D)
            self.w_val = nn.Linear(hid, D)
        else:
            raise ValueError(f"unknown write_controller: {cfg.write_controller!r}")
        if cfg.write_input not in ("pre_read", "post_read"):
            raise ValueError(f"unknown write_input: {cfg.write_input!r}")
        if cfg.cand_bounds not in ("tanh", "sigmoid"):
            raise ValueError(f"unknown cand_bounds: {cfg.cand_bounds!r}")
        self.write_input = cfg.write_input
        self.write_controller = cfg.write_controller
        self.cand_bounds = cfg.cand_bounds
        self.ln2 = _make_norm(D, cfg.norm)
        self.mlp = nn.Sequential(
            nn.Linear(D, cfg.mlp_mult * D),
            nn.GELU(),
            nn.Linear(cfg.mlp_mult * D, D),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def _write_features(self, h: torch.Tensor) -> torch.Tensor:
        if self.write_controller == "mlp":
            return F.gelu(self.w_hidden(h))
        return h

    def init_cache(self, batch: int, device: torch.device) -> dict:
        D, K, H = self.cfg.d_model, self.cfg.n_registers, self.cfg.n_heads
        return {
            "ks": [],                                             # 每步 (B, H, dh)
            "vs": [],
            "regs": torch.zeros(batch, K, D, device=device),      # 动态账本 s_t
            "owner": torch.full((batch, K), -1, dtype=torch.long, device=device),
            "last_read": torch.full((batch, K), 0.0, device=device),
            "raddr_hist": [],                                     # 每步读出地址 (B, K)，诊断用
            "t": 0,
        }

    def step(self, x: torch.Tensor, cache: dict):
        """处理一个时间步 x:(B, D)。返回 (x_next, read_addr, write_addr)。"""
        B = x.shape[0]
        D, H = self.cfg.d_model, self.cfg.n_heads
        dh = D // H

        # ---------- 静态账本：对只读 token 账本的因果 attention ----------
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]                 # (B, H, dh)
        cache["ks"].append(k)
        cache["vs"].append(v)
        Kmat = torch.stack(cache["ks"], dim=1)                    # (B, t, H, dh)
        Vmat = torch.stack(cache["vs"], dim=1)
        scores = torch.einsum("bhd,bthd->bht", q, Kmat) / math.sqrt(dh)
        attn = scores.softmax(dim=-1)                             # (B, H, t)
        ctx = torch.einsum("bht,bthd->bhd", attn, Vmat).reshape(B, D)
        x = x + self.drop(self.proj(ctx))

        # ---------- 动态账本：content-addressed 读 ----------
        regs = cache["regs"]                                      # (B, K, D)
        rq = self.w_read(h)                                       # (B, D)
        rscore = torch.einsum("bd,bkd->bk", rq, regs) / math.sqrt(D)
        raddr = rscore.softmax(dim=-1)                            # (B, K)
        read = torch.einsum("bk,bkd->bd", raddr, regs)
        x = x + read
        cache["last_read"] = raddr.detach()
        cache["raddr_hist"].append(raddr.detach())

        # ---------- 动态账本：门控替换写（erase-before-write） ----------
        # 写输入开关：pre_read = 读出前的 h（当前/旧实现）；post_read = 读出后的 LN1(x + read)
        h_w = h if self.write_input == "pre_read" else self.ln1(x)
        z = self._write_features(h_w)
        addr = self.w_addr(z).softmax(dim=-1)                     # (B, K)
        gate = torch.sigmoid(self.w_gate(z))                      # (B, D)
        if self.cand_bounds == "sigmoid":
            cand = torch.sigmoid(self.w_val(z))                   # (B, D)，Δ∈(0,1) 非负
        else:
            cand = torch.tanh(self.w_val(z))                      # (B, D)，Δ∈(-1,1)
        w = addr.unsqueeze(-1) * gate.unsqueeze(1)                # (B, K, D)
        cache["regs"] = (1.0 - w) * regs + w * cand.unsqueeze(1)

        # provenance：被写得最多的寄存器记录当前 token id
        winner = addr.argmax(dim=-1)                              # (B,)
        owner = cache["owner"]
        t = cache["t"]
        for b in range(B):
            owner[b, winner[b]] = t

        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, raddr, addr


class LedgeredAttentionLM(nn.Module):
    """双账本模型：静态账本（只读 attention） + 动态账本（K 个可写寄存器）。"""

    def __init__(self, cfg: LAConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([LedgeredLayer(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = _make_norm(cfg.d_model, cfg.norm)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim)

    def forward(self, idx: torch.Tensor, return_audit: bool = False):
        """idx:(B, T) -> logits:(B, T, out_dim)。"""
        B, T = idx.shape
        x = self.embed(idx)
        caches = [layer.init_cache(B, idx.device) for layer in self.layers]
        outs = []
        write_hist = []
        for t in range(T):
            h = x[:, t]
            step_w = []
            for layer, cache in zip(self.layers, caches):
                cache["t"] = t
                h, _, waddr = layer.step(h, cache)
                step_w.append(waddr.detach())
            outs.append(h)
            write_hist.append(step_w)
        logits = self.head(self.ln_f(torch.stack(outs, dim=1)))
        if return_audit:
            return logits, caches, write_hist
        return logits


class CausalBlock(nn.Module):
    """对照基线：标准前馈堆叠 Transformer 块（无动态账本，深度固定）。"""

    def __init__(self, cfg: LAConfig):
        super().__init__()
        self.cfg = cfg
        D, H = cfg.d_model, cfg.n_heads
        dh = D // H
        self.ln1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D)
        self.mlp = nn.Sequential(
            nn.Linear(D, cfg.mlp_mult * D),
            nn.GELU(),
            nn.Linear(cfg.mlp_mult * D, D),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # x:(B, T, D)
        B, T, D = x.shape
        H = self.cfg.n_heads
        dh = D // H
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]        # (B, T, H, dh)
        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        ctx = torch.einsum("bhts,bshd->bthd", attn, v).reshape(B, T, D)
        x = x + self.drop(self.proj(ctx))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class TransformerLM(nn.Module):
    """对照基线：深度可调的标准 Transformer。"""

    def __init__(self, cfg: LAConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([CausalBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim)
        self.pos = nn.Embedding(4096, cfg.d_model)

    def forward(self, idx: torch.Tensor, return_audit: bool = False):
        B, T = idx.shape
        x = self.embed(idx) + self.pos(torch.arange(T, device=idx.device))
        for layer in self.layers:
            x = layer(x)
        logits = self.head(self.ln_f(x))
        if return_audit:
            return logits, None, None
        return logits


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())