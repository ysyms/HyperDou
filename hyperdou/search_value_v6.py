"""
HyperDou v6 Stage 2B / 3B 专用搜索叶估值与开局叫分价值网络 (ai/v6/search_value_v6.py)

严格实现 docs/V6_MASTER_STAGE2B_STAGE3B_BLUEPRINT.md 第 2.2 & 2.4 节：
1. PostActionValueNetV6 (V_ψ(w')):
   - Post-Action 状态值取代 134 动作槽 Q(w, a)，输入 100% 对齐 (oracle_local [..., 15, 10], global [..., 30])；
   - 4-Head Hydra 认知集成 + 冻结随机先验网络 (Osband Randomized Priors)，在 OOD 暗牌/怪招状态上自动激发认知分歧；
   - 鞅一致倍率分解 (Martingale-Consistent Multiplier Factorization)：剥离已发生倍率 M(u)，预测物理不变的
     地主胜率 p_win(w') 与条件剩余炸弹+春天指数分布 P(k_rem = r | Win/Loss, w') (r in {0,1,2,3,>=4})，
     同时零重训严格兼容 Exponential (2^k) 与 AlphaDou (1 / 2k) 两种计分制！
   - 1D Wasserstein-1 (W_1) 分布分歧惩罚的认知下界 LCB + 正齐次一致性谱风险效用 U_rho(Z) = (1-rho)*E[Z] + rho*CVaR_0.15(Z)；
   - 4-Mode Pluribus 零展开续局通道：{0: Blueprint, 1: Tempo-Rush, 2: Bomb-Hold, 3: Coop-Block}。
2. OpeningValueNetV6 (V_ψ^open):
   - 轻量级开局 3-Seat 归一化价值网 (~1.4M 参数)，对 N=256 发牌粒子 × 3 地主归属 (768 态) 单次前向 < 1.5 ms，
     直接驱动 One-Pass 6-Ply Auction CFR+ 叫分+加倍求解器 (< 10 ms)！
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperdou.ftt_model import (
    FTTInputEmbedder,
    FieldOnlyBlock,
    GLOBAL_SLOTS,
    LOCAL_SLOTS_ORACLE,
    NUM_FIELDS,
    NUM_LOCAL_FIELDS,
    RMSNorm,
)

NUM_K_BINS = 5  # k_rem (或 k_total) in {0, 1, 2, 3, >=4}
NUM_CONT_MODES = 4  # 0: Blueprint, 1: Tempo-Rush, 2: Bomb-Hold, 3: Coop-Block
NUM_HYDRA_HEADS = 4
OUTCOME_LOGITS_PER_MODE = 1 + 2 * NUM_K_BINS  # 1 (p_win) + 5 (k|Win) + 5 (k|Loss) = 11


def compute_bomb_spring_multiplier(k_total: torch.Tensor, score_mode: str = "exponential") -> torch.Tensor:
    """
    将总炸弹+春天次数 k_total 映射为对应规则的倍率因子（支持两种主流斗地主计分制）：
      - exponential (DouZero / FPDou / PerfectDou / 常见线上规则): 2^k
      - alphadou (AlphaDou / VecFttEnvV6 默认规则): 1 if k == 0 else 2 * k
    """
    k_clamped = k_total.clamp(min=0, max=12)
    if score_mode == "alphadou":
        kf = k_clamped.float()
        return torch.where(k_clamped == 0, torch.ones_like(kf), 2.0 * kf)
    # 默认 exponential: 2^k
    return torch.pow(2.0, k_clamped.float())


def build_sorted_outcome_support_and_pmf(
    p_win_ll: torch.Tensor,          # [...] 地主胜率 in (0, 1)
    p_k_win: torch.Tensor,           # [..., 5] P(k_rem=r | LL Win)
    p_k_loss: torch.Tensor,          # [..., 5] P(k_rem=r | LL Loss)
    b_played: torch.Tensor,          # [...] 已打出炸弹数 (int/float, 可广播)
    hero_role: int = 0,              # 0=Landlord, 1/2=Farmer
    base_unit: Optional[torch.Tensor] = None,  # [...] 英雄单倍底分 (如 PurePlay: LL=6, FM=3; 默认 LL=2, FM=1)
    score_mode: str = "exponential",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    从物理不变的 (p_win_ll, p_k_win, p_k_loss) 与已发生炸弹数 b_played 精确合成
    严格升序排列的 10 点离散收益支撑 V_sorted [..., 10] 与对应概率质量 PMF [..., 10]！
    顺序：
      - 0..4: 英雄输牌分值 (r = 4, 3, 2, 1, 0 -> 从最惨负分到最小负分严格递增)
      - 5..9: 英雄赢牌分值 (r = 0, 1, 2, 3, 4 -> 从最小正分到最大正分严格递增)
    严格升序保证后续 CVaR 与 1D Wasserstein-1 (W_1) 均可 O(10) 无排序闭式计算！
    """
    device = p_win_ll.device
    k_rem_asc = torch.arange(NUM_K_BINS, device=device, dtype=torch.long)  # [0, 1, 2, 3, 4]
    k_rem_desc = torch.flip(k_rem_asc, dims=[0])                           # [4, 3, 2, 1, 0]

    b_exp = b_played.long().unsqueeze(-1)  # [..., 1]
    mult_asc = compute_bomb_spring_multiplier(b_exp + k_rem_asc, score_mode=score_mode)    # [..., 5]
    mult_desc = compute_bomb_spring_multiplier(b_exp + k_rem_desc, score_mode=score_mode)  # [..., 5]

    if base_unit is None:
        unit = torch.full_like(p_win_ll, 2.0 if hero_role == 0 else 1.0).unsqueeze(-1)
    else:
        unit = base_unit.float().unsqueeze(-1)

    v_loss = -unit * mult_desc  # [..., 5], 严格递增 (最负 -> 最轻负)
    v_win = unit * mult_asc     # [..., 5], 严格递增 (最轻正 -> 最正)
    v_sorted = torch.cat([v_loss, v_win], dim=-1)  # [..., 10]

    pw = p_win_ll.float().clamp(1e-6, 1.0 - 1e-6).unsqueeze(-1)
    if hero_role == 0:
        # 英雄=地主：英雄赢 = LL Win，英雄输 = LL Loss
        pmf_loss = (1.0 - pw) * torch.flip(p_k_loss.float(), dims=[-1])
        pmf_win = pw * p_k_win.float()
    else:
        # 英雄=农民：英雄赢 = LL Loss，英雄输 = LL Win
        pmf_loss = pw * torch.flip(p_k_win.float(), dims=[-1])
        pmf_win = (1.0 - pw) * p_k_loss.float()

    pmf = torch.cat([pmf_loss, pmf_win], dim=-1).clamp(min=0.0)
    pmf = pmf / pmf.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return v_sorted, pmf


def spectral_ev_cvar_sorted(
    v_sorted: torch.Tensor,  # [..., K] 严格升序
    pmf: torch.Tensor,       # [..., K] 归一化概率
    rho: float = 0.06,
    tau: float = 0.15,
) -> torch.Tensor:
    """严格升序离散分布上的 O(K) 精确一致性谱风险效用 U_rho(Z) = (1-rho)*E[Z] + rho*CVaR_tau(Z)"""
    ev = (pmf * v_sorted).sum(dim=-1)
    if rho <= 1e-8:
        return ev
    cdf = torch.cumsum(pmf, dim=-1)
    prev_cdf = cdf - pmf
    tail_mass = (cdf.clamp(max=float(tau)) - prev_cdf.clamp(max=float(tau))).clamp(min=0.0)
    cvar = (tail_mass * v_sorted).sum(dim=-1) / max(1e-8, float(tau))
    return (1.0 - float(rho)) * ev + float(rho) * cvar


def wasserstein1_sorted(
    v_sorted: torch.Tensor,  # [..., E, K] 或 [..., 1, K] 严格升序共享支撑
    pmf_e: torch.Tensor,     # [..., E, K] 各集成头概率
    pmf_bar: torch.Tensor,   # [..., 1, K] 平均分布
) -> torch.Tensor:
    """
    1D 离散分布精确 Earth Mover's Distance (W_1)：
      W_1(p_e, p_bar) = sum_{j=0}^{K-2} |CDF_e(j) - CDF_bar(j)| * (v_{j+1} - v_j)
    返回 [..., E]（与 v_sorted 同量纲，严格正齐次！）
    """
    cdf_e = torch.cumsum(pmf_e, dim=-1)[..., :-1]
    cdf_bar = torch.cumsum(pmf_bar, dim=-1)[..., :-1]
    dv = (v_sorted[..., 1:] - v_sorted[..., :-1]).clamp(min=0.0)
    return ((cdf_e - cdf_bar).abs() * dv).sum(dim=-1)


class _HydraHead(nn.Module):
    """单个 Hydra 认知头：可训练 2x256 MLP + 冻结随机先验锚点 (Osband Randomized Prior)"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, prior_scale: float = 0.25):
        super().__init__()
        self.prior_scale = float(prior_scale)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.prior = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # 冻结随机先验：永远不参与梯度更新，确保在未见 OOD 状态下 4 头必然产生强认知分歧！
        for p in self.prior.parameters():
            p.requires_grad_(False)
        # 正交初始化随机先验，放大跨头独立性
        for m in self.prior.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h) + self.prior_scale * self.prior(h)


class PostActionValueNetV6(nn.Module):
    """
    HyperDou v6 专用 Post-Action 4-Head Epistemic-LCB + 4-Mode 续局 + 鞅一致倍率分解价值网 V_ψ(w')。
    输入与 FTTOracleCriticV6 100% 字节一致：
      oracle_local_tokens: [..., 15, 10] uint8/long
      global_tokens:       [..., 30]     uint8/long
    输出：
      raw_logits: [..., E=4, M=4, 11]
        - [..., 0]     : 地主胜率 logit_win
        - [..., 1:6]   : P(k_rem | LL Win) logits
        - [..., 6:11]  : P(k_rem | LL Loss) logits
    """

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 4,
        n_heads: int = 4,
        ffn_dim: int = 512,
        num_heads_ensemble: int = NUM_HYDRA_HEADS,
        num_modes: int = NUM_CONT_MODES,
        head_hidden: int = 256,
        prior_scale: float = 0.25,
    ):
        super().__init__()
        self.num_heads_ensemble = int(num_heads_ensemble)
        self.num_modes = int(num_modes)
        self.cfg = {
            "d_model": d_model,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "ffn_dim": ffn_dim,
            "num_heads_ensemble": self.num_heads_ensemble,
            "num_modes": self.num_modes,
            "head_hidden": head_hidden,
            "prior_scale": prior_scale,
        }
        self.embed = FTTInputEmbedder(d_model=d_model, local_slots=LOCAL_SLOTS_ORACLE)
        self.blocks = nn.ModuleList([FieldOnlyBlock(d_model, n_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)

        # 状态汇聚：局部 15 点数均值 + 局部最大池化 + 全局轨道 token -> 投影至 d_model
        self.state_pool_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            RMSNorm(d_model),
        )
        out_dim = self.num_modes * OUTCOME_LOGITS_PER_MODE
        self.hydra_heads = nn.ModuleList(
            [_HydraHead(d_model, head_hidden, out_dim, prior_scale=prior_scale) for _ in range(self.num_heads_ensemble)]
        )

    def encode_state(self, oracle_local_tokens: torch.Tensor, global_tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(oracle_local_tokens, global_tokens)
        for blk in self.blocks:
            x = blk(x)
        h = self.final_norm(x)  # [..., 16, d]
        h_loc = h[..., :NUM_LOCAL_FIELDS, :]
        h_glob = h[..., NUM_LOCAL_FIELDS, :]
        h_mean = h_loc.mean(dim=-2)
        h_max = h_loc.amax(dim=-2)
        return self.state_pool_proj(torch.cat([h_mean, h_max, h_glob], dim=-1))

    def forward(
        self,
        oracle_local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """返回 [..., E, M, 11] 原始 logits"""
        h_s = self.encode_state(oracle_local_tokens, global_tokens)
        lead = h_s.shape[:-1]
        outs = [head(h_s).view(*lead, self.num_modes, OUTCOME_LOGITS_PER_MODE) for head in self.hydra_heads]
        return torch.stack(outs, dim=-3)  # [..., E, M, 11]

    def decode_lcb_modes(
        self,
        raw_logits: torch.Tensor,           # [..., E, M, 11]
        b_played: torch.Tensor,             # [...] 已打出炸弹数 (0..8)
        hero_role: int = 0,
        base_unit: Optional[torch.Tensor] = None,  # [...] 单倍基础分
        score_mode: str = "exponential",
        rho_risk: float = 0.06,
        tau_cvar: float = 0.15,
        beta_ep: float = 1.0,
        objective: str = "adp",             # "adp" (期望得分+谱风险) 或 "wp" (纯胜率最大化, 输出 [-1, +1])
    ) -> Dict[str, torch.Tensor]:
        """
        一次性计算所有 M=4 续局模式下的：
          - v_lcb:    [..., M] Wasserstein-1 增强 Epistemic Lower Confidence Bound
          - v_mean:   [..., M] 4 头平均谱风险效用 (或 WP 模式下 [-1,+1] 期望胜率差)
          - sigma_ep: [..., M] 联合认知不确定度 sqrt(Var(u_e) + mean(W_1^2))
          - p_win_ll: [..., M] 4 头平均地主胜率（供残局/tie-break 诊断）
        """
        lg = raw_logits.float()
        p_win_ll = torch.sigmoid(lg[..., 0])               # [..., E, M]
        if objective == "wp":
            p_hero = p_win_ll if hero_role == 0 else (1.0 - p_win_ll)
            u_em = 2.0 * p_hero - 1.0                      # [..., E, M] in [-1, +1]
            u_mean = u_em.mean(dim=-2)                     # [..., M]
            u_var = (u_em - u_mean.unsqueeze(-2)).pow(2).mean(dim=-2)
            # 1D W_1 on binary {-1, +1} equals 2 * |p_e - p_bar| = |u_e - u_mean| -> sqrt(2 * Var(u_e))
            sigma_ep = torch.sqrt((2.0 * u_var).clamp(min=1e-12))
            v_lcb = u_mean - float(beta_ep) * sigma_ep
            return {
                "v_lcb": v_lcb,
                "v_mean": u_mean,
                "sigma_ep": sigma_ep,
                "p_win_ll": p_win_ll.mean(dim=-2),
            }

        p_k_win = F.softmax(lg[..., 1:6], dim=-1)          # [..., E, M, 5]
        p_k_loss = F.softmax(lg[..., 6:11], dim=-1)        # [..., E, M, 5]

        # 将 b_played 和 base_unit 广播到 [..., E, M]
        b_em = b_played.unsqueeze(-1).unsqueeze(-1).expand_as(p_win_ll)
        unit_em = None if base_unit is None else base_unit.float().unsqueeze(-1).unsqueeze(-1).expand_as(p_win_ll)

        v_sorted, pmf = build_sorted_outcome_support_and_pmf(
            p_win_ll=p_win_ll,
            p_k_win=p_k_win,
            p_k_loss=p_k_loss,
            b_played=b_em,
            hero_role=hero_role,
            base_unit=unit_em,
            score_mode=score_mode,
        )  # [..., E, M, 10]

        # 每个头、每个模式的谱风险效用 [..., E, M]
        u_em = spectral_ev_cvar_sorted(v_sorted, pmf, rho=rho_risk, tau=tau_cvar)
        u_mean = u_em.mean(dim=-2)  # [..., M]
        u_var = (u_em - u_mean.unsqueeze(-2)).pow(2).mean(dim=-2)  # [..., M]

        # 计算各头分布相对平均分布的 1D Wasserstein-1 平方均值 [..., M]
        # 转置为 [..., M, E, 10] 方便沿 E 维求均值与 W_1
        pmf_me = pmf.transpose(-3, -2)          # [..., M, E, 10]
        v_me = v_sorted.transpose(-3, -2)       # [..., M, E, 10]
        pmf_bar = pmf_me.mean(dim=-2, keepdim=True)  # [..., M, 1, 10]
        w1 = wasserstein1_sorted(v_me, pmf_me, pmf_bar)  # [..., M, E]
        w1_sq_mean = w1.pow(2).mean(dim=-1)     # [..., M]

        sigma_ep = torch.sqrt((u_var + w1_sq_mean).clamp(min=1e-12))
        v_lcb = u_mean - float(beta_ep) * sigma_ep
        return {
            "v_lcb": v_lcb,
            "v_mean": u_mean,
            "sigma_ep": sigma_ep,
            "p_win_ll": p_win_ll.mean(dim=-2),
        }

    def compute_loss(
        self,
        raw_logits: torch.Tensor,            # [..., E, M, 11]
        ll_won: torch.Tensor,                # [...] bool/float (1.0=地主胜, 0.0=农民胜)
        k_rem: torch.Tensor,                 # [...] int64 in 0..4
        mode_ids: Optional[torch.Tensor] = None,        # [...] int64 in 0..3 (None -> 仅训 mode 0 或全模)
        valid_mask: Optional[torch.Tensor] = None,      # [...] bool
        boot_mask: Optional[torch.Tensor] = None,       # [..., E] float/bool 每头自助采样掩码
        sample_weight: Optional[torch.Tensor] = None,   # [...] float 权重
    ) -> Dict[str, torch.Tensor]:
        """
        精确离散似然损失：
          L = BCE(logit_win, ll_won) + ll_won * CE(k_win, k_rem) + (1 - ll_won) * CE(k_loss, k_rem)
        严格无连续分箱涂抹伪影！
        """
        lg = raw_logits.float()  # [..., E, M, 11]
        E = lg.size(-3)
        M = lg.size(-2)
        lead_shape = lg.shape[:-3]

        if mode_ids is not None:
            idx_m = mode_ids.long().clamp(0, M - 1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            idx_m = idx_m.expand(*lead_shape, E, 1, OUTCOME_LOGITS_PER_MODE)
            sel = lg.gather(-2, idx_m).squeeze(-2)  # [..., E, 11]
        else:
            sel = lg[..., 0, :]  # [..., E, 11]

        y_win = ll_won.float().unsqueeze(-1).expand(*lead_shape, E)
        y_k = k_rem.long().clamp(0, NUM_K_BINS - 1).unsqueeze(-1).expand(*lead_shape, E)

        bce = F.binary_cross_entropy_with_logits(sel[..., 0], y_win, reduction="none")  # [..., E]
        ce_w = F.cross_entropy(
            sel[..., 1:6].reshape(-1, NUM_K_BINS), y_k.reshape(-1), reduction="none"
        ).view(*lead_shape, E)
        ce_l = F.cross_entropy(
            sel[..., 6:11].reshape(-1, NUM_K_BINS), y_k.reshape(-1), reduction="none"
        ).view(*lead_shape, E)

        loss_per = bce + y_win * ce_w + (1.0 - y_win) * ce_l  # [..., E]

        w = torch.ones_like(loss_per)
        if valid_mask is not None:
            w = w * valid_mask.float().unsqueeze(-1)
        if boot_mask is not None:
            w = w * boot_mask.float()
        if sample_weight is not None:
            w = w * sample_weight.float().unsqueeze(-1)

        w_sum = w.sum().clamp(min=1.0)
        total_loss = (loss_per * w).sum() / w_sum
        with torch.no_grad():
            pred_win = (sel[..., 0].mean(dim=-1) > 0.0).float()
            vm = valid_mask.float() if valid_mask is not None else torch.ones(lead_shape, device=lg.device)
            win_acc = ((pred_win == ll_won.float()).float() * vm).sum() / vm.sum().clamp(min=1.0)
            bce_mean = (bce * w).sum() / w_sum
            k_ce_mean = ((y_win * ce_w + (1.0 - y_win) * ce_l) * w).sum() / w_sum
        return {
            "loss": total_loss,
            "bce_win": bce_mean.detach(),
            "ce_krem": k_ce_mean.detach(),
            "win_acc": win_acc.detach(),
        }


class OpeningValueNetV6(nn.Module):
    """
    HyperDou v6 开局归一化价值头 V_ψ^open(h_L, h_D, h_U, bot) (~1.4M 参数)：
    单次前向预测底分=1、无加倍条件下：
      - 地主胜率 p_win
      - 条件总炸弹+春天指数分布 P(k_total = r | Win/Loss) (r in {0,1,2,3,>=4})
    配合 forward_all_3_landlords(h0, h1, h2, bot) 在 < 1.5 ms 内评估 256×3 = 768 个发牌粒子，
    直接为 One-Pass 6-Ply Auction CFR+ 提供整棵拍卖树全部 64+ 叶节点的精确收益！
    """

    def __init__(
        self,
        d_model: int = 192,
        num_layers: int = 3,
        n_heads: int = 4,
        ffn_dim: int = 384,
    ):
        super().__init__()
        self.cfg = {
            "d_model": d_model,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "ffn_dim": ffn_dim,
        }
        # 15 点数场各 4 槽位: (hand_L:0..4, hand_D:0..4, hand_U:0..4, bottom:0..4)
        self.slot_embs = nn.ModuleList([nn.Embedding(6, d_model) for _ in range(4)])
        self.rank_pos = nn.Parameter(torch.randn(NUM_LOCAL_FIELDS, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, d_model) * 0.02)
        # 显式手牌结构汇总特征 (7 维): [L炸弹数, D炸弹数, U炸弹数, L火箭, D火箭, U火箭, 底牌含王/2数]
        self.summary_proj = nn.Linear(7, d_model)
        self.blocks = nn.ModuleList([FieldOnlyBlock(d_model, n_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, OUTCOME_LOGITS_PER_MODE),
        )

    def forward(
        self,
        hand_l: torch.Tensor,   # [..., 15] 地主 20 张 (已含底牌)
        hand_d: torch.Tensor,   # [..., 15] 下家农民 17 张
        hand_u: torch.Tensor,   # [..., 15] 上家农民 17 张
        bottom: torch.Tensor,   # [..., 15] 3 张底牌
    ) -> torch.Tensor:
        """返回 [..., 11] logits: [logit_win, logits_k_win(5), logits_k_loss(5)]"""
        lead = hand_l.shape[:-1]
        hl = hand_l.reshape(-1, NUM_LOCAL_FIELDS).long().clamp(0, 4)
        hd = hand_d.reshape(-1, NUM_LOCAL_FIELDS).long().clamp(0, 4)
        hu = hand_u.reshape(-1, NUM_LOCAL_FIELDS).long().clamp(0, 4)
        bt = bottom.reshape(-1, NUM_LOCAL_FIELDS).long().clamp(0, 4)
        N = hl.size(0)

        x_loc = (
            self.slot_embs[0](hl)
            + self.slot_embs[1](hd)
            + self.slot_embs[2](hu)
            + self.slot_embs[3](bt)
            + self.rank_pos.unsqueeze(0)
        )  # [N, 15, d]

        # 显式炸弹 / 火箭 / 高牌底牌结构特征
        bombs_l = (hl[:, :13] == 4).float().sum(dim=-1)
        bombs_d = (hd[:, :13] == 4).float().sum(dim=-1)
        bombs_u = (hu[:, :13] == 4).float().sum(dim=-1)
        rk_l = ((hl[:, 13] > 0) & (hl[:, 14] > 0)).float()
        rk_d = ((hd[:, 13] > 0) & (hd[:, 14] > 0)).float()
        rk_u = ((hu[:, 13] > 0) & (hu[:, 14] > 0)).float()
        bot_hi = bt[:, 12:].float().sum(dim=-1) / 3.0
        summ = torch.stack([bombs_l, bombs_d, bombs_u, rk_l, rk_d, rk_u, bot_hi], dim=-1)
        x_cls = self.cls_token.expand(N, -1).unsqueeze(1) + self.summary_proj(summ).unsqueeze(1)  # [N, 1, d]

        x = torch.cat([x_loc, x_cls], dim=1)  # [N, 16, d]
        for blk in self.blocks:
            x = blk(x)
        h = self.final_norm(x)
        h_feat = torch.cat([h[:, NUM_LOCAL_FIELDS, :], h[:, :NUM_LOCAL_FIELDS, :].mean(dim=1)], dim=-1)
        out = self.head(h_feat)
        return out.view(*lead, OUTCOME_LOGITS_PER_MODE)

    def decode_normalized_gl(
        self,
        raw_logits: torch.Tensor,        # [..., 11]
        score_mode: str = "alphadou",
        rho_risk: float = 0.06,
        tau_cvar: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        """
        将开局 logits 解码为单农民归一化地主净期望 G_L（底分=1、无加倍；正值=地主赢，地主双倍收支为 +2*G_L），
        直接兼容 solve_6ply_auction_cfr(v_open_ll)！
        """
        lg = raw_logits.float()
        p_win = torch.sigmoid(lg[..., 0])
        p_k_win = F.softmax(lg[..., 1:6], dim=-1)
        p_k_loss = F.softmax(lg[..., 6:11], dim=-1)
        b_zero = torch.zeros_like(p_win, dtype=torch.long)
        unit_one = torch.ones_like(p_win)

        v_sorted, pmf = build_sorted_outcome_support_and_pmf(
            p_win_ll=p_win,
            p_k_win=p_k_win,
            p_k_loss=p_k_loss,
            b_played=b_zero,
            hero_role=0,
            base_unit=unit_one,
            score_mode=score_mode,
        )
        g_ev = (pmf * v_sorted).sum(dim=-1)
        g_spec = spectral_ev_cvar_sorted(v_sorted, pmf, rho=rho_risk, tau=tau_cvar)
        return {"g_ev": g_ev, "g_spec": g_spec, "p_win": p_win}

    @torch.no_grad()
    def forward_all_3_landlords(
        self,
        h0: torch.Tensor,      # [N, 15] Seat 0 初始 17 张
        h1: torch.Tensor,      # [N, 15] Seat 1 初始 17 张
        h2: torch.Tensor,      # [N, 15] Seat 2 初始 17 张
        bottom: torch.Tensor,  # [N, 15] 3 张底牌
        score_mode: str = "alphadou",
        rho_risk: float = 0.06,
    ) -> torch.Tensor:
        """
        One-Pass 6-Ply Auction CFR+ 专用极速入口：
        一次性把 N 个 54 张发牌粒子展开为 N×3 种地主归属 (L=0,1,2) 并单次 GPU 前向，
        返回 v_open_ll [N, 3] 直接送入 solve_6ply_auction_cfr！
        """
        hL = torch.stack([h0 + bottom, h1 + bottom, h2 + bottom], dim=1)  # [N, 3, 15]
        hD = torch.stack([h1, h2, h0], dim=1)
        hU = torch.stack([h2, h0, h1], dim=1)
        bot3 = bottom.unsqueeze(1).expand(-1, 3, -1)
        lg = self.forward(hL, hD, hU, bot3)  # [N, 3, 11]
        dec = self.decode_normalized_gl(lg, score_mode=score_mode, rho_risk=rho_risk)
        return dec["g_spec"]  # [N, 3]

    def compute_loss(
        self,
        raw_logits: torch.Tensor,  # [N, 11]
        ll_won: torch.Tensor,      # [N]
        k_total: torch.Tensor,     # [N] in 0..4
    ) -> Dict[str, torch.Tensor]:
        lg = raw_logits.float()
        y_win = ll_won.float()
        y_k = k_total.long().clamp(0, NUM_K_BINS - 1)
        bce = F.binary_cross_entropy_with_logits(lg[:, 0], y_win, reduction="none")
        ce_w = F.cross_entropy(lg[:, 1:6], y_k, reduction="none")
        ce_l = F.cross_entropy(lg[:, 6:11], y_k, reduction="none")
        loss = (bce + y_win * ce_w + (1.0 - y_win) * ce_l).mean()
        with torch.no_grad():
            acc = ((lg[:, 0] > 0.0).float() == y_win).float().mean()
        return {
            "loss": loss,
            "bce_win": bce.mean().detach(),
            "ce_ktotal": (y_win * ce_w + (1.0 - y_win) * ce_l).mean().detach(),
            "win_acc": acc.detach(),
        }


def extract_martingale_episode_targets(
    glob: torch.Tensor,            # [B, T, 30] uint8/long
    seat_scores_done: torch.Tensor,# [B, T, 3] float32 (终局步三家得分)
    dones: torch.Tensor,           # [B, T] bool
    valid_step: torch.Tensor,      # [B, T] bool (非 Phase::Over 占位帧)
    score_mode: str = "alphadou",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    从完整滚动片段反推每一步出牌态的物理不变鞅标签：
      - ll_won [B, T] float (1.0=地主赢, 0.0=农民赢)
      - k_rem  [B, T] int64 (剩余炸弹+春天次数 in 0..4)
      - has_tgt [B, T] bool (仅对本片段内观测到非流局完结且处于 Playing 阶段的步为 True)
    """
    B, T, _ = glob.shape
    device = glob.device
    ll_won_out = torch.zeros((B, T), device=device, dtype=torch.float32)
    k_rem_out = torch.zeros((B, T), device=device, dtype=torch.long)
    has_tgt = torch.zeros((B, T), device=device, dtype=torch.bool)

    b_idx = torch.arange(B, device=device)
    cur_has = torch.zeros(B, device=device, dtype=torch.bool)
    cur_ll_won = torch.zeros(B, device=device, dtype=torch.float32)
    cur_k_total = torch.zeros(B, device=device, dtype=torch.long)

    # 双倍槽位编码 (0->1, 1->2, 2->4)
    for t in range(T - 1, -1, -1):
        dt = dones[:, t] & valid_step[:, t]
        if dt.any():
            ll_seat = glob[:, t, 3].long().clamp(0, 2)
            sc_ll = seat_scores_done[b_idx, t, ll_seat]
            non_draw = dt & (sc_ll.abs() > 1e-4)

            bid = glob[:, t, 9].long().clamp(min=1, max=3).float()
            d_l = torch.pow(2.0, glob[:, t, 10].long().clamp(0, 2).float())
            d_d = torch.pow(2.0, glob[:, t, 11].long().clamp(0, 2).float())
            d_u = torch.pow(2.0, glob[:, t, 12].long().clamp(0, 2).float())
            base_ll = (bid * d_l * (d_d + d_u)).clamp(min=1.0)
            mult = (sc_ll.abs() / base_ll).clamp(min=1.0)

            if score_mode == "auto":
                # 严格按 VecFttEnvV6 模式号反推倍率制：mode==1 (Bid123) 为 AlphaDou 线性 2k，mode==0/2 (PurePlay/Bid123Double) 为指数 2^k！
                is_ad = glob[:, t, 0] == 1
                k_ad = torch.where(mult <= 1.5, torch.zeros_like(mult), torch.round(mult * 0.5)).long()
                k_exp = torch.round(torch.log2(mult)).long()
                k_tot = torch.where(is_ad, k_ad, k_exp)
            elif score_mode == "alphadou":
                k_tot = torch.where(mult <= 1.5, torch.zeros_like(mult), torch.round(mult * 0.5)).long()
            else:
                k_tot = torch.round(torch.log2(mult)).long()
            k_tot = k_tot.clamp(0, 12)

            cur_has = torch.where(dt, non_draw, cur_has)
            cur_ll_won = torch.where(non_draw, (sc_ll > 0.0).float(), cur_ll_won)
            cur_k_total = torch.where(non_draw, k_tot, cur_k_total)

        phase_t = glob[:, t, 1].long()
        is_play = valid_step[:, t] & ((phase_t == 2) | (phase_t == 3))
        ok_t = is_play & cur_has
        b_played_t = glob[:, t, 20].long().clamp(0, 12)
        k_rem_t = (cur_k_total - b_played_t).clamp(0, NUM_K_BINS - 1)

        ll_won_out[:, t] = torch.where(ok_t, cur_ll_won, torch.zeros_like(cur_ll_won))
        k_rem_out[:, t] = torch.where(ok_t, k_rem_t, torch.zeros_like(k_rem_t))
        has_tgt[:, t] = ok_t

    return ll_won_out, k_rem_out, has_tgt
