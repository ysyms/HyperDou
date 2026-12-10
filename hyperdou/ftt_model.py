"""
HyperDou v6: Full FTT-L6 Actor + 51-bin Symlog HL-Gauss FTTOracleCriticV6 + EMAgnet
严格对齐 MIT Field-Time Transformers (arXiv:2611.35759) 与 src/fsm134.rs 134 维通道分配：
- 15 条局部点数轨道 (k=0..14: 3..2, BJ, RJ) + 1 条全局轨道 (k=15)
- 局部轨道 8 槽位：
    0: self_hand (0..4)
    1: played_self (0..4)
    2: played_down (0..4)
    3: played_up (0..4)
    4: bottom_cards (0..4, 未亮底=5)
    5: assembling_cards (0..4)
    6: table_to_beat (0..4)
    7: unseen_rem (0..4)
- 全局轨道 30 槽位（每槽位离散码 0..31）
- GQA (6 Query / 2 KV heads, head_dim=64) 滑窗 W=64 RoPE 时序注意力 + 可选 FP8/BF16 环形 KV Cache
- 134 维原位点数读出头（123 局部 + 11 全局），与 src/fsm134.rs ID 0..133 精确一一对应
- 中心化全知 FTTOracleCriticV6 (L=4 Field-Only + 51-bin Symlog HL-Gauss)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperdou.hl_gauss import SymlogHLGauss

NUM_LOCAL_FIELDS = 15
NUM_FIELDS = 16  # 15 local + 1 global
LOCAL_SLOTS_OBS = 8
LOCAL_SLOTS_ORACLE = 10  # +2: down_hand(0..4), up_hand(0..4)
GLOBAL_SLOTS = 30
NUM_FSM_ACTIONS = 134

# 局部 10 个通道各自有效的点数上限（严格对齐 src/fsm134.rs 123 个局部动作）
# L0:15, L1:13, L2:13, L3:13, L4:13, L5:13, L6:13, L7:12, L8:10, L9:8 -> sum = 123
LOCAL_CHANNEL_RANK_LIMITS: Tuple[int, ...] = (15, 13, 13, 13, 13, 13, 13, 12, 10, 8)
assert sum(LOCAL_CHANNEL_RANK_LIMITS) == 123


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class SwiGLU(nn.Module):
    """FTT 附录 C: SwiGLU 前馈层，宽度默认 2d"""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def _build_rope_cache(max_len: int, head_dim: int, base: float = 10000.0, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [max_len, half]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x: [N, H, T, D]
    cos, sin: [T, D/2] 或 [N, 1, T, D/2]
    """
    orig_dtype = x.dtype
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2).to(orig_dtype)


@dataclass
class TemporalKVCache:
    """单层环形 KV Cache，支持 BF16 或 FP8 (E4M3) 显存压缩"""
    k: torch.Tensor  # [B*16, n_kv_heads, W, head_dim]
    v: torch.Tensor  # [B*16, n_kv_heads, W, head_dim]
    ep_id: torch.Tensor  # [B, W] 每槽位所属对局 ID（跨局严禁注意力穿透）
    pos: torch.Tensor  # [B] 当前对局步数计数
    write_ptr: torch.Tensor  # [B] 环形写指针 0..W-1
    use_fp8: bool = False


class TemporalGQAAttention(nn.Module):
    """
    单轨道跨时间步因果滑窗 GQA 注意力 (n_q=6, n_kv=2, head_dim=64, W=64, RoPE)。
    支持：
      1) forward_seq: 序列训练（强制不跨越 ep_ids 局边界 + 滑窗 W 因果掩码）
      2) forward_step: 推理/采样单步增量前向（环形 KV Cache，支持 FP8 E4M3）
    """

    def __init__(
        self,
        d_model: int = 384,
        n_q_heads: int = 6,
        n_kv_heads: int = 2,
        window_size: int = 64,
        max_rope_len: int = 512,
    ):
        super().__init__()
        assert d_model % n_q_heads == 0
        assert n_q_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.kv_repeat = n_q_heads // n_kv_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, n_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        cos, sin = _build_rope_cache(max_rope_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.kv_repeat == 1:
            return x
        N, Hkv, T, D = x.shape
        return x.unsqueeze(2).expand(N, Hkv, self.kv_repeat, T, D).reshape(N, self.n_q_heads, T, D)

    def forward_seq(self, x: torch.Tensor, ep_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [B, T, K, d]
        ep_ids: [B, T] (long) 同局相同 ID；跨局不互相关注
        """
        B, T, K, D = x.shape
        # 将 (B, K) 折叠到 batch 维，每条轨道独立沿 T 做滑窗因果注意力
        xf = x.permute(0, 2, 1, 3).reshape(B * K, T, D)

        q = self.q_proj(xf).view(B * K, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xf).view(B * K, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xf).view(B * K, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)

        # 构造 [B, 1, T, T] 因果滑窗 + 同局掩码 (True=允许关注)
        t_idx = torch.arange(T, device=x.device)
        diff = t_idx.unsqueeze(1) - t_idx.unsqueeze(0)  # q_t - k_t
        win_mask = (diff >= 0) & (diff < self.window_size)  # [T, T]

        if ep_ids is not None:
            same_ep = ep_ids.unsqueeze(2) == ep_ids.unsqueeze(1)  # [B, T, T]
            attn_mask = (win_mask.unsqueeze(0) & same_ep)  # [B, T, T]
            # 扩展到 [B*K, 1, T, T]
            attn_mask = attn_mask.unsqueeze(1).expand(B, K, T, T).reshape(B * K, 1, T, T)
        else:
            attn_mask = win_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B * K, T, D)
        out = self.o_proj(out)
        return out.view(B, K, T, D).permute(0, 2, 1, 3).contiguous()

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype, use_fp8: bool = False) -> TemporalKVCache:
        store_dtype = torch.float8_e4m3fn if (use_fp8 and hasattr(torch, "float8_e4m3fn")) else dtype
        k = torch.zeros(batch_size * NUM_FIELDS, self.n_kv_heads, self.window_size, self.head_dim, device=device, dtype=store_dtype)
        v = torch.zeros_like(k)
        ep_id = torch.full((batch_size, self.window_size), -1, device=device, dtype=torch.long)
        pos = torch.zeros(batch_size, device=device, dtype=torch.long)
        write_ptr = torch.zeros(batch_size, device=device, dtype=torch.long)
        return TemporalKVCache(k=k, v=v, ep_id=ep_id, pos=pos, write_ptr=write_ptr, use_fp8=(store_dtype == torch.float8_e4m3fn))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cache: TemporalKVCache,
        cur_ep_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        单微步增量前向（无重算，环形 KV Cache 更新）：
        x_step: [B, K, d]
        cur_ep_id: [B] long
        """
        B, K, D = x_step.shape
        xf = x_step.reshape(B * K, 1, D)

        q = self.q_proj(xf).view(B * K, 1, self.n_q_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(xf).view(B * K, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(xf).view(B * K, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 统一步指针 RoPE 查表与连续槽位写入（零 32K 散射索引 + torch.compile 友好）
        p_idx_0 = cache.pos[0] % self.rope_cos.size(0)
        cos = self.rope_cos[p_idx_0].view(1, 1, 1, -1)
        sin = self.rope_sin[p_idx_0].view(1, 1, 1, -1)
        q = _apply_rope(q, cos, sin)
        k_new = _apply_rope(k_new, cos, sin)

        w_slot = cache.write_ptr[:1]  # [1] long
        k_store = k_new.to(cache.k.dtype) if cache.k.dtype != k_new.dtype else k_new
        v_store = v_new.to(cache.v.dtype) if cache.v.dtype != v_new.dtype else v_new
        cache.k.index_copy_(2, w_slot, k_store)
        cache.v.index_copy_(2, w_slot, v_store)
        cache.ep_id.index_copy_(1, w_slot, cur_ep_id.unsqueeze(1))

        # 零拷贝 GQA BMM 解码（彻底消除 _repeat_kv 拷贝 3x KV Cache 的 TB 级冗余显存带宽！）
        k_raw = cache.k.to(q.dtype) if cache.k.dtype != q.dtype else cache.k  # [B*K, Hkv, W, D_head]
        v_raw = cache.v.to(q.dtype) if cache.v.dtype != q.dtype else cache.v
        qg = q.view(B * K, self.n_kv_heads, self.kv_repeat, self.head_dim)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(qg, k_raw.transpose(-2, -1)) * scale  # [B*K, Hkv, rep, W]
        valid_mask = (cache.ep_id == cur_ep_id.unsqueeze(1))  # [B, W]
        neg_val = -1e4 if q.dtype == torch.float16 else -1e9
        scores = (
            scores.view(B, K, self.n_kv_heads, self.kv_repeat, self.window_size)
            .masked_fill(~valid_mask[:, None, None, None, :], neg_val)
            .view(B * K, self.n_kv_heads, self.kv_repeat, self.window_size)
        )
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(attn, v_raw)  # [B*K, Hkv, rep, D_head]
        out = self.o_proj(out.reshape(B * K, D))

        cache.write_ptr.add_(1).remainder_(self.window_size)
        cache.pos.add_(1)
        return out.view(B, K, D)


class CrossFieldAttention(nn.Module):
    """同时间步跨 16 条轨道 (15 点数 + 1 全局) 的全连接多头自注意力"""

    def __init__(self, d_model: int = 384, n_heads: int = 6):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., K, d]"""
        orig_shape = x.shape
        K, D = orig_shape[-2], orig_shape[-1]
        xf = x.reshape(-1, K, D)
        N = xf.size(0)
        qkv = self.qkv(xf).view(N, K, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = self.o_proj(out.transpose(1, 2).reshape(N, K, D))
        return out.view(orig_shape)


class FTTBlock(nn.Module):
    """单层 FTT 块：Temporal GQA -> Cross-Field Attention -> SwiGLU"""

    def __init__(
        self,
        d_model: int = 384,
        n_q_heads: int = 6,
        n_kv_heads: int = 2,
        ffn_dim: int = 768,
        window_size: int = 64,
    ):
        super().__init__()
        self.norm_t = RMSNorm(d_model)
        self.attn_t = TemporalGQAAttention(d_model, n_q_heads, n_kv_heads, window_size)
        self.norm_f = RMSNorm(d_model)
        self.attn_f = CrossFieldAttention(d_model, n_q_heads)
        self.norm_ff = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward_seq(self, x: torch.Tensor, ep_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn_t.forward_seq(self.norm_t(x), ep_ids=ep_ids)
        x = x + self.attn_f(self.norm_f(x))
        x = x + self.ffn(self.norm_ff(x))
        return x

    def forward_step(self, x_step: torch.Tensor, cache: TemporalKVCache, cur_ep_id: torch.Tensor) -> torch.Tensor:
        x_step = x_step + self.attn_t.forward_step(self.norm_t(x_step), cache, cur_ep_id)
        x_step = x_step + self.attn_f(self.norm_f(x_step))
        x_step = x_step + self.ffn(self.norm_ff(x_step))
        return x_step


class FieldOnlyBlock(nn.Module):
    """FTT 中心化 Critic 专用块（无时序注意力，全状态 Markovian Field-Only Attention + SwiGLU）"""

    def __init__(self, d_model: int = 384, n_heads: int = 6, ffn_dim: int = 768):
        super().__init__()
        self.norm_f = RMSNorm(d_model)
        self.attn_f = CrossFieldAttention(d_model, n_heads)
        self.norm_ff = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_f(self.norm_f(x))
        x = x + self.ffn(self.norm_ff(x))
        return x


def _pack_134_from_fields(local_out: torch.Tensor, global_out: torch.Tensor, has_bins: bool = False) -> torch.Tensor:
    """
    将局部轨道输出与全局轨道输出按 src/fsm134.rs 精确 ID 序拼接为 [..., 134] (has_bins=False) 或 [..., 134, B] (has_bins=True)。
    """
    parts = []
    if has_bins:
        for ch_idx, r_lim in enumerate(LOCAL_CHANNEL_RANK_LIMITS):
            parts.append(local_out[..., :r_lim, ch_idx, :])
        parts.append(global_out)
        return torch.cat(parts, dim=-2)
    else:
        for ch_idx, r_lim in enumerate(LOCAL_CHANNEL_RANK_LIMITS):
            parts.append(local_out[..., :r_lim, ch_idx])
        parts.append(global_out)
        return torch.cat(parts, dim=-1)


class FTTInputEmbedder(nn.Module):
    """将 15 个局部点数槽位 + 1 个全局槽位嵌入为 [..., 16, d_model]"""

    def __init__(
        self,
        d_model: int = 384,
        local_slots: int = LOCAL_SLOTS_OBS,
        local_vocab_per_slot: int = 8,
        global_slots: int = GLOBAL_SLOTS,
        global_vocab_per_slot: int = 32,
    ):
        super().__init__()
        self.local_slots = local_slots
        self.local_vocab_per_slot = local_vocab_per_slot
        self.global_slots = global_slots
        self.global_vocab_per_slot = global_vocab_per_slot

        self.local_emb = nn.Embedding(local_slots * local_vocab_per_slot, d_model)
        self.global_emb = nn.Embedding(global_slots * global_vocab_per_slot, d_model)
        self.field_pos = nn.Parameter(torch.randn(NUM_FIELDS, d_model) * 0.02)

        self.register_buffer(
            "local_offsets",
            torch.arange(local_slots, dtype=torch.long) * local_vocab_per_slot,
            persistent=False,
        )
        self.register_buffer(
            "global_offsets",
            torch.arange(global_slots, dtype=torch.long) * global_vocab_per_slot,
            persistent=False,
        )

    def forward(self, local_tokens: torch.Tensor, global_tokens: torch.Tensor) -> torch.Tensor:
        """
        local_tokens:  [..., 15, local_slots]  (long, values in 0..local_vocab_per_slot-1)
        global_tokens: [..., global_slots]     (long, values in 0..global_vocab_per_slot-1)
        返回: [..., 16, d_model]
        """
        l_idx = local_tokens.long().clamp(0, self.local_vocab_per_slot - 1) + self.local_offsets
        g_idx = global_tokens.long().clamp(0, self.global_vocab_per_slot - 1) + self.global_offsets

        l_vec = self.local_emb(l_idx).sum(dim=-2)  # [..., 15, d]
        g_vec = self.global_emb(g_idx).sum(dim=-2).unsqueeze(-2)  # [..., 1, d]
        x = torch.cat([l_vec, g_vec], dim=-2)
        return x + self.field_pos


class FTTActorV6(nn.Module):
    """
    HyperDou v6 主力策略网络 Full FTT-L6 (默认 d=384, L=6, GQA 6Q/2KV, W=64, 134 维原位读出)。
    参数量 ~14.2M，单次前向同时输出全部 134 维动作 Logits。
    """

    def __init__(
        self,
        d_model: int = 384,
        num_layers: int = 6,
        n_q_heads: int = 6,
        n_kv_heads: int = 2,
        ffn_dim: int = 768,
        window_size: int = 64,
    ):
        super().__init__()
        self.cfg = {
            "d_model": d_model,
            "num_layers": num_layers,
            "n_q_heads": n_q_heads,
            "n_kv_heads": n_kv_heads,
            "ffn_dim": ffn_dim,
            "window_size": window_size,
        }
        self.embed = FTTInputEmbedder(d_model=d_model, local_slots=LOCAL_SLOTS_OBS)
        self.blocks = nn.ModuleList(
            [FTTBlock(d_model, n_q_heads, n_kv_heads, ffn_dim, window_size) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        # 原位读出：15 点数场各读出 10 个通道，全局场读出 11 个通道
        self.local_head = nn.Linear(d_model, 10, bias=True)
        self.global_head = nn.Linear(d_model, 11, bias=True)

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        h = self.final_norm(h)
        local_logits = self.local_head(h[..., :NUM_LOCAL_FIELDS, :])  # [..., 15, 10]
        global_logits = self.global_head(h[..., NUM_LOCAL_FIELDS, :])  # [..., 11]
        return _pack_134_from_fields(local_logits, global_logits, has_bins=False)

    def forward_seq(
        self,
        local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
        ep_ids: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        local_tokens:  [B, T, 15, 8]
        global_tokens: [B, T, 30]  (global_tokens[..., 4] = 物理席位 seat in 0..2)
        ep_ids:        [B, T]
        legal_mask:    [B, T, 134] bool (可选)
        返回: [B, T, 134] logits

        严格零泄漏硬隔离：时序注意力键永久锁死为 stream_id = ep_id * 4 + seat_id，
        数学保证同局不同席位（包括对手之间、上下家农民队友之间）注意力权重严格等于 0.0！
        """
        seat_ids = global_tokens[..., 4].long().clamp(0, 3)
        if ep_ids is not None:
            stream_ids = ep_ids.long() * 4 + seat_ids
        else:
            stream_ids = seat_ids
        x = self.embed(local_tokens, global_tokens)
        for blk in self.blocks:
            x = blk.forward_seq(x, ep_ids=stream_ids)
        logits = self._readout(x)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        return logits

    def init_kv_caches(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16, use_fp8: bool = False
    ) -> List[TemporalKVCache]:
        return [blk.attn_t.init_cache(batch_size, device, dtype, use_fp8=use_fp8) for blk in self.blocks]

    @staticmethod
    @torch.no_grad()
    def advance_caches_empty(caches: List[TemporalKVCache], steps: int = 1) -> None:
        """
        零泄漏推理专用：在外部对手/其他席位出手时，不读取任何对手手牌也不调用前向网络，
        仅推进环形 KV Cache 的空槽位 (ep_id = -1) 与 RoPE 步计数，保持与训练态 100% 比特等价！
        """
        for _ in range(int(steps)):
            for c in caches:
                w_slot = c.write_ptr[:1]
                c.ep_id.index_fill_(1, w_slot, -1)
                c.write_ptr.add_(1).remainder_(c.ep_id.size(1))
                c.pos.add_(1)

    def forward_step(
        self,
        local_tokens_step: torch.Tensor,
        global_tokens_step: torch.Tensor,
        caches: List[TemporalKVCache],
        cur_ep_id: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        单微步增量前向（采样 / 推理端吃满 KV Cache，强制按 stream_id = ep_id * 4 + seat 严格隔离席位！）：
        local_tokens_step:  [B, 15, 8]
        global_tokens_step: [B, 30]
        cur_ep_id:          [B]
        返回: [B, 134] logits
        """
        seat_step = global_tokens_step[:, 4].long().clamp(0, 3)
        cur_stream_id = cur_ep_id.long() * 4 + seat_step
        x = self.embed(local_tokens_step, global_tokens_step)
        for blk, cache in zip(self.blocks, caches):
            x = blk.forward_step(x, cache, cur_stream_id)
        logits = self._readout(x)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        return logits

    def split_muon_adamw_params(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """
        严格按 FTT 附录 C 分组：
        - Muon: 所有 2D 注意力投影、SwiGLU 矩阵、Actor 读出权重矩阵
        - AdamW: Embedding 表、field_pos、RMSNorm 增益、偏置
        """
        muon_params, adamw_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and ("emb" not in name) and ("field_pos" not in name):
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params


class FTTOracleCriticV6(nn.Module):
    """
    HyperDou v6 中心化全信息 51 分箱 Symlog HL-Gauss 动作价值网络 (Oracle Q-Critic)。
    仅在训练期与搜索后台使用，输入包含三家完整真实暗牌（局部 10 槽位 + 全局 30 槽位），
    单次前向输出全部 134 个微步动作在 51 个分箱上的 Logits 矩阵 [..., 134, 51]。
    """

    def __init__(
        self,
        d_model: int = 384,
        num_layers: int = 4,
        n_heads: int = 6,
        ffn_dim: int = 768,
        num_bins: int = 51,
        vmax_raw: float = 64.0,
        sigma_ratio: float = 0.65,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.cfg = {
            "d_model": d_model,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "ffn_dim": ffn_dim,
            "num_bins": num_bins,
            "vmax_raw": vmax_raw,
            "sigma_ratio": sigma_ratio,
        }
        self.hl_gauss = SymlogHLGauss(num_bins=num_bins, vmax_raw=vmax_raw, sigma_ratio=sigma_ratio)
        self.embed = FTTInputEmbedder(d_model=d_model, local_slots=LOCAL_SLOTS_ORACLE)
        self.blocks = nn.ModuleList([FieldOnlyBlock(d_model, n_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.local_q_head = nn.Linear(d_model, 10 * num_bins, bias=True)
        self.global_q_head = nn.Linear(d_model, 11 * num_bins, bias=True)

    def forward(
        self,
        oracle_local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        oracle_local_tokens: [..., 15, 10]
        global_tokens:       [..., 30]
        返回: [..., 134, 51] bin logits
        """
        x = self.embed(oracle_local_tokens, global_tokens)
        for blk in self.blocks:
            x = blk(x)
        h = self.final_norm(x)
        lead = h.shape[:-2]
        local_q = self.local_q_head(h[..., :NUM_LOCAL_FIELDS, :]).view(*lead, NUM_LOCAL_FIELDS, 10, self.num_bins)
        global_q = self.global_q_head(h[..., NUM_LOCAL_FIELDS, :]).view(*lead, 11, self.num_bins)
        return _pack_134_from_fields(local_q, global_q, has_bins=True)

    def split_muon_adamw_params(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """FTT 附录 C：Critic 输出头交给 AdamW，其余 2D 隐藏矩阵交给 Muon"""
        muon_params, adamw_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim == 2
                and ("emb" not in name)
                and ("field_pos" not in name)
                and ("_q_head" not in name)
            ):
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params


class EMAgnetManager:
    """
    EMAgnet (arXiv:2606.23995) 参数空间连续滑移磁铁 + 评估专用高衰减 EMA 管理器：
    - magnet: 每轮更新后平滑滑移 theta_mag <- (1 - tau_mag) * theta_mag + tau_mag * theta (默认 tau=0.002)
    - eval_ema: 评估/部署专用平滑副本 (默认 beta=0.9995)
    """

    def __init__(self, actor: FTTActorV6, tau_magnet: float = 0.002, beta_eval: float = 0.9995):
        self.tau_magnet = float(tau_magnet)
        self.beta_eval = float(beta_eval)
        self.magnet = copy.deepcopy(actor).eval()
        self.eval_ema = copy.deepcopy(actor).eval()
        for p in self.magnet.parameters():
            p.requires_grad_(False)
        for p in self.eval_ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, actor: FTTActorV6) -> None:
        t_m = self.tau_magnet
        b_e = self.beta_eval
        for p_m, p_a in zip(self.magnet.parameters(), actor.parameters()):
            p_m.mul_(1.0 - t_m).add_(p_a.data, alpha=t_m)
        for p_e, p_a in zip(self.eval_ema.parameters(), actor.parameters()):
            p_e.mul_(b_e).add_(p_a.data, alpha=1.0 - b_e)


def coupled_power_schedule(step: int, t_plateau: int = 8000) -> float:
    """FTT 附录 C Eq.(C.3) 耦合幂律衰减因子 f(i) = min(1, T / max(1, i))"""
    return min(1.0, float(t_plateau) / float(max(1, step)))


def compute_vrpo_emagnet_actor_loss(
    logits: torch.Tensor,
    old_logp: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    legal_mask: torch.Tensor,
    magnet_logits: torch.Tensor,
    role_weights: Optional[torch.Tensor] = None,
    clip_eps: float = 0.20,
    kappa_rev_kl: float = 0.02,
    lambda_mag: float = 0.03,
    ent_coef: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    FTT 附录 C Eq.(C.2) 步内逆向 KL 阻尼 + EMAgnet 连续磁铁正则 + 可微熵正则 Actor 目标：
      c_t = stop_grad(A_norm - kappa * log(rho_t))
      L_clip = -E[ min(rho_t * c_t, clip(rho_t, 1-eps, 1+eps) * c_t) ]
      L_mag  = lambda_mag * E[ KL(pi_mag || pi_theta) ]
      L_ent  = -ent_coef * E[ H(pi_theta) ]
    """
    masked_logits = logits.float().masked_fill(~legal_mask, -1e9)
    masked_mag = magnet_logits.detach().float().masked_fill(~legal_mask, -1e9)

    log_pi = F.log_softmax(masked_logits, dim=-1)
    pi = torch.where(legal_mask, F.softmax(masked_logits, dim=-1), torch.zeros_like(masked_logits))
    log_mag = F.log_softmax(masked_mag, dim=-1)
    pi_mag = torch.where(legal_mask, F.softmax(masked_mag, dim=-1), torch.zeros_like(masked_mag))

    cur_logp = log_pi.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    log_ratio = (cur_logp - old_logp.float()).clamp(-4.0, 4.0)
    rho = torch.exp(log_ratio)

    # FTT Eq.(C.2): c_t 视为常数（stop_grad）
    c_t = (advantages.float() - kappa_rev_kl * log_ratio).detach()
    surr1 = rho * c_t
    surr2 = rho.clamp(1.0 - clip_eps, 1.0 + clip_eps) * c_t
    loss_pg_per = -torch.minimum(surr1, surr2)

    # EMAgnet 前向 KL(pi_mag || pi_theta) 与策略熵 H(pi_theta)
    safe_log_pi = torch.where(legal_mask, log_pi, torch.zeros_like(log_pi))
    safe_log_mag = torch.where(legal_mask, log_mag, torch.zeros_like(log_mag))
    kl_mag_per = (pi_mag * (safe_log_mag - safe_log_pi)).sum(dim=-1).clamp(min=0.0)
    ent_per = -(pi * safe_log_pi).sum(dim=-1)

    if role_weights is not None:
        w = role_weights.float()
        w_sum = w.sum()
        if w_sum > 1e-6:
            w_norm = w / w_sum
            loss_pg = (loss_pg_per * w_norm).sum()
            loss_mag = (kl_mag_per * w_norm).sum()
            ent_val = (ent_per * w_norm).sum()
        else:
            loss_pg = (loss_pg_per * 0.0).sum()
            loss_mag = (kl_mag_per * 0.0).sum()
            ent_val = (ent_per * 0.0).sum()
    else:
        loss_pg = loss_pg_per.mean()
        loss_mag = kl_mag_per.mean()
        ent_val = ent_per.mean()

    total_loss = loss_pg + lambda_mag * loss_mag - float(ent_coef) * ent_val
    return {
        "loss": total_loss,
        "loss_pg": loss_pg.detach(),
        "kl_mag": loss_mag.detach(),
        "entropy": ent_val.detach(),
    }


def compute_cf_mtd_loss(
    logits: torch.Tensor,
    target_actions: torch.Tensor,
    macro_adv_weights: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """
    CF-MTD (价值过滤优势加权多老师蒸馏) 损失：
    - 同一宏动作拆解出的所有微步共享起始状态的整牌优势权重 macro_adv_weights >= 0（由中心化 Critic 过滤掉劣招后赋权）
    - 由条件概率链式法则，微步交叉熵之和数学精确等价于整牌对数似然！
    """
    masked_logits = logits.float().masked_fill(~legal_mask, -1e9)
    ce_per = F.cross_entropy(masked_logits.reshape(-1, NUM_FSM_ACTIONS), target_actions.reshape(-1), reduction="none")
    w = macro_adv_weights.float().reshape(-1).clamp(min=0.0)
    return (ce_per * w).sum() / w.sum().clamp(min=1e-6)
