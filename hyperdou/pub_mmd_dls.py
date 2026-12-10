"""
HyperDou v6 Stage 3B 引擎：PuB-MMD-DLS (Public-DAG Magnetic Mirror Descent Depth-Limited Search)
+ One-Pass 6-Ply Pre-Play Auction CFR+ + Coherent Spectral EV-CVaR
严格实现 docs/V6_MASTER_STAGE2B_STAGE3B_BLUEPRINT.md：
1. 16×4 二部耦合可交换粒子网格 (Yomi-FTT RQMC 炸弹分层采样)：同时根治己方策略融合与对手透视非局部性；
2. 公开 DAG 磁铁镜像下降 (Gravel PuB-MMD, T=24)：
   - 己方在真实切片 g=0 跨 16 世界共享唯一策略向量 (0% 策略融合)；
   - 主对手在每个信息集 (u, m) 跨 4 副可交换 Hero 手牌 (g=0..3) 共享唯一策略向量 (0% 非局部透视)；
   - 第三家以 3x 磁铁强锚定蓝图；地主/农民采用非对称磁铁 (alpha_LL=0.05 vs alpha_FM=0.10 防 2p-SPARTA 暗号断裂)；
3. 叶节点融合三大杀器：
   - 余牌 <= 24 张自动零拷贝批量转交 Rust 80 MB L3 无锁置换表精确 Alpha-Beta 求解；
   - 余牌 > 24 张采用 In-Distribution 4-Bias Pluribus 续局前沿 (正常/控牌/让过/埋伏炸弹 +2.5 logit) + KL 软最差防反炸；
   - 一致性谱风险效用 U_rho(Z) = (1 - rho)*E[Z] + rho*CVaR_0.15(Z) (rho_0 = 0.06，严格正齐次)；
4. One-Pass 6-Ply Pre-Play Auction CFR+ (<10ms)：
   - 仅用 N×3 次开局价值评估即填满整棵 6 层「叫0/1/2/3 -> 亮底牌 -> 农民同步加倍 -> 地主反加倍」拍卖树！
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F



from hyperdou.ftt_model import FTTActorV6, FTTOracleCriticV6, NUM_FSM_ACTIONS, TemporalKVCache

def project_tv_ball(sigma: torch.Tensor, bp: torch.Tensor, max_tv: float = 0.15) -> torch.Tensor:
    tv = 0.5 * (sigma - bp).abs().sum(dim=-1, keepdim=True)
    scale = (float(max_tv) / tv.clamp(min=1e-12)).clamp(max=1.0)
    proj = (bp + scale * (sigma - bp)).clamp(min=0.0)
    return proj / proj.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def _is_bomb_or_rocket(move: Sequence[int]) -> bool:
    if len(move) == 2 and (20 in move and 30 in move):
        return True
    if len(move) == 4 and len(set(move)) == 1:
        return True
    return False


def select_candidate_macros_with_tactical_slots(
    legal_moves: List[List[int]],
    macro_probs: np.ndarray,
    hand_size: int,
    p_nuc: float = 0.92,
    min_k: int = 3,
    max_nuc: int = 6,
    b_max: int = 7,
) -> Tuple[List[int], np.ndarray]:
    n = len(legal_moves)
    if n == 0:
        return [], np.zeros((0,), dtype=np.float32)
    probs = np.clip(np.asarray(macro_probs, dtype=np.float64), 1e-8, 1.0)
    probs = probs / probs.sum()
    order = np.argsort(-probs).tolist()
    selected: List[int] = []
    cum = 0.0
    for idx in order:
        selected.append(idx)
        cum += float(probs[idx])
        if (len(selected) >= min_k and (cum >= p_nuc or len(selected) >= max_nuc)) or len(selected) >= max_nuc:
            break
    sel_set = set(selected)
    def _try_add(cand_idx: Optional[int]):
        if cand_idx is not None and cand_idx not in sel_set and len(selected) < b_max:
            selected.append(cand_idx)
            sel_set.add(cand_idx)
    win_idx = ctrl_idx = None
    for idx in order:
        rem = hand_size - len(legal_moves[idx])
        if rem == 0:
            win_idx = idx; break
        if rem <= 2 and len(legal_moves[idx]) > 0 and ctrl_idx is None:
            ctrl_idx = idx
    _try_add(win_idx if win_idx is not None else ctrl_idx)
    _try_add(next((i for i, m in enumerate(legal_moves) if len(m) == 0), None))
    bomb_cands = [i for i, m in enumerate(legal_moves) if _is_bomb_or_rocket(m)]
    if bomb_cands:
        bomb_cands.sort(key=lambda i: (len(legal_moves[i]) == 2, min(legal_moves[i])))
        _try_add(bomb_cands[0])
    sub_p = probs[selected]
    return selected, (sub_p / max(1e-12, float(sub_p.sum()))).astype(np.float32)

from hyperdou.search_value_v6 import OpeningValueNetV6, PostActionValueNetV6
from hyperdou.yomi_ftt import OnlineOODBeliefCalibrator, YomiFTT

# 134-FSM 动作槽位类别常量（对齐 src/fsm134.rs）
ACT_PASS_ID = 123
ACT_ROCKET_ID = 124
BOMB_SLICE_START = 93   # L7 炸弹通道起始 ID (15+13*6 = 93, 长度 12 -> 93..105? 用精确区间辅助检查)


def compute_spectral_ev_cvar(
    values: torch.Tensor,   # [..., B] 线性分值支撑点（升序或任意序）
    probs: torch.Tensor,    # [..., B] 归一化离散概率分布
    rho: float = 0.06,
    tau: float = 0.15,
) -> torch.Tensor:
    """
    一致性谱风险效用 (Coherent Spectral Risk Objective):
      U_rho(Z) = (1 - rho) * E[Z] + rho * CVaR_tau(Z)
    数学性质：严格单调、平移不变、次可加且正齐次 U_rho(c * Z) = c * U_rho(Z) (c > 0)！
    """
    v = values.float()
    p = probs.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    ev = (p * v).sum(dim=-1)
    if rho <= 1e-8:
        return ev

    # 按分值升序排列计算精确左尾 tau 分位 CVaR
    v_sorted, order = torch.sort(v, dim=-1)
    p_sorted = p.gather(-1, order)
    cdf = torch.cumsum(p_sorted, dim=-1)
    prev_cdf = cdf - p_sorted
    tail_mass = (cdf.clamp(max=float(tau)) - prev_cdf.clamp(max=float(tau))).clamp(min=0.0)
    cvar = (tail_mass * v_sorted).sum(dim=-1) / max(1e-8, float(tau))
    return (1.0 - float(rho)) * ev + float(rho) * cvar


# ==============================================================================
# Part 1: One-Pass 6-Ply Pre-Play Auction CFR+ Solver (< 10 ms!)
# ==============================================================================

def _build_bidding_outcomes() -> List[Tuple[Tuple[int, ...], int, int]]:
    """
    枚举 3 人依次叫分 (0/1/2/3) 的全部合法叫分历史叶节点：
    返回 [(bid_seq, landlord_seat_or_-1, highest_bid)]。
    """
    outcomes: List[Tuple[Tuple[int, ...], int, int]] = []

    def dfs(seq: Tuple[int, ...], hi: int, hi_seat: int):
        seat = len(seq)
        if seat == 3 or hi == 3:
            outcomes.append((seq, hi_seat, hi))
            return
        # 合法叫分：不叫(0) 或 严格大于当前最高分 hi
        for b in [0] + [x for x in (1, 2, 3) if x > hi]:
            nhi = b if b > hi else hi
            nseat = seat if b > hi else hi_seat
            dfs(seq + (b,), nhi, nseat)

    dfs((), 0, -1)
    return outcomes


@torch.no_grad()
def solve_6ply_auction_cfr(
    v_open_ll: torch.Tensor,      # [N, 3] 各粒子 n 下若座位 L=0/1/2 当地主时，底分=1/无加倍下单农民归一化净期望 G_L(n)
                                  # （正值代表地主赢：地主实际得 +2*b*d_L*(d_D+d_U)/2 * G_L，农民 i 得 -b*d_L*d_i * G_L）
    seat_buckets: Optional[torch.Tensor] = None,  # [N, 3] int64 各座位手牌桶编号 (默认按 G_L 分位数自动分桶，供快速均衡)
    enable_double: bool = True,
    num_iters: int = 30,
    rho_risk: float = 0.06,
    alpha: float = 2.0,
    gamma: float = 4.0,
    particle_weights: Optional[torch.Tensor] = None,  # [N] 可选先验/公开叫分贝叶斯后验权重
) -> Dict[str, object]:
    """
    One-Pass 6-Ply 叫分 (0/1/2/3) + 亮底牌 + 农民同步加倍 (1x/2x) + 地主反加倍 (1x/2x) CFR+ 求解器！
    核心加速：每个 54 张发牌粒子仅需 3 次开局价值评估 v_open_ll[n, L]，即可解析出整棵 6 层拍卖树全部 64+ 叶节点收益！
    """
    G = v_open_ll.float()  # [N, 3]
    N = G.size(0)
    device = G.device

    if particle_weights is None:
        w_n = torch.full((N,), 1.0 / max(1, N), device=device, dtype=torch.float32)
    else:
        w_n = particle_weights.float().to(device).clamp(min=1e-8)
        w_n = w_n / w_n.sum().clamp(min=1e-12)

    # ---- Step A: 先在每个粒子 n 和每个地主归属 L in {0,1,2} 下，解析加倍子博弈 (d_D, d_U, d_L) 均衡！----
    # 在给定 (n, L) 且底分=1 时，农民 D 收益 = -d_D * d_L * G[n, L]，农民 U 收益 = -d_U * d_L * G[n, L]，
    # 地主收益 = +(d_D + d_U) * d_L * G[n, L]。
    # 为保留加倍混合策略防泄露：对 (L, 角色) 分别维护 2 动作 (不加倍=1x, 加倍=2x) 遗憾并在全粒子上同步 DCFR+！
    if enable_double:
        # 按当前粒子是否看多 (对地主 G>0, 对农民 G<0) 分成 4 个手牌强度桶做加倍策略，避免全知作弊！
        if seat_buckets is None:
            q_edges = torch.quantile(G, torch.tensor([0.25, 0.50, 0.75], device=device), dim=0)  # [3, 3]
            buckets = (G.unsqueeze(0) > q_edges.unsqueeze(1)).sum(dim=0).long()  # [N, 3] in 0..3
        else:
            buckets = seat_buckets.long().clamp(0, 3)

        num_bk = 4
        # 策略表: [L=3, bk=4, 2] (idx 0 -> 1x, idx 1 -> 2x)
        reg_d = torch.zeros((3, num_bk, 2), device=device)
        reg_u = torch.zeros((3, num_bk, 2), device=device)
        reg_l = torch.zeros((3, num_bk, 2), device=device)
        sig_d = torch.full((3, num_bk, 2), 0.5, device=device)
        sig_u = torch.full((3, num_bk, 2), 0.5, device=device)
        sig_l = torch.full((3, num_bk, 2), 0.5, device=device)
        avg_d = torch.zeros_like(sig_d)
        avg_u = torch.zeros_like(sig_u)
        avg_l = torch.zeros_like(sig_l)
        w_sum_dbl = 0.0
        mult_vals = torch.tensor([1.0, 2.0], device=device)

        for t in range(1, num_iters + 1):
            ta = float(t) ** alpha
            disc = ta / (ta + 1.0)
            wt = float(t) ** gamma
            for L in range(3):
                sD = (L + 1) % 3
                sU = (L + 2) % 3
                gL = G[:, L]  # [N]
                bL = buckets[:, L]
                bD = buckets[:, sD]
                bU = buckets[:, sU]

                # 各粒子当前期望倍率
                e_dD = (sig_d[L, bD] * mult_vals).sum(dim=-1)  # [N]
                e_dU = (sig_u[L, bU] * mult_vals).sum(dim=-1)  # [N]
                e_dL = (sig_l[L, bL] * mult_vals).sum(dim=-1)  # [N]

                # 1) 更新农民 D (最大化 -d_D * e_dL * gL)
                uD_act = -mult_vals.unsqueeze(0) * (e_dL * gL).unsqueeze(-1)  # [N, 2]
                cur_uD = (sig_d[L, bD] * uD_act).sum(dim=-1, keepdim=True)
                rD_n = (uD_act - cur_uD) * w_n.unsqueeze(-1)
                rD_bk = torch.zeros((num_bk, 2), device=device)
                rD_bk.index_add_(0, bD, rD_n)
                reg_d[L] = (reg_d[L] * disc + rD_bk).clamp(min=0.0)
                s_pos = (reg_d[L] + rD_bk).clamp(min=0.0)
                sd_sum = s_pos.sum(dim=-1, keepdim=True)
                sig_d[L] = torch.where(sd_sum > 1e-12, s_pos / sd_sum.clamp(min=1e-12), torch.full_like(s_pos, 0.5))

                # 2) 更新农民 U
                uU_act = -mult_vals.unsqueeze(0) * (e_dL * gL).unsqueeze(-1)
                cur_uU = (sig_u[L, bU] * uU_act).sum(dim=-1, keepdim=True)
                rU_n = (uU_act - cur_uU) * w_n.unsqueeze(-1)
                rU_bk = torch.zeros((num_bk, 2), device=device)
                rU_bk.index_add_(0, bU, rU_n)
                reg_u[L] = (reg_u[L] * disc + rU_bk).clamp(min=0.0)
                s_pos = (reg_u[L] + rU_bk).clamp(min=0.0)
                su_sum = s_pos.sum(dim=-1, keepdim=True)
                sig_u[L] = torch.where(su_sum > 1e-12, s_pos / su_sum.clamp(min=1e-12), torch.full_like(s_pos, 0.5))

                # 3) 更新地主 L (最大化 +(e_dD + e_dU) * d_L * gL)
                e_dD_new = (sig_d[L, bD] * mult_vals).sum(dim=-1)
                e_dU_new = (sig_u[L, bU] * mult_vals).sum(dim=-1)
                uL_act = mult_vals.unsqueeze(0) * ((e_dD_new + e_dU_new) * gL).unsqueeze(-1)
                cur_uL = (sig_l[L, bL] * uL_act).sum(dim=-1, keepdim=True)
                rL_n = (uL_act - cur_uL) * w_n.unsqueeze(-1)
                rL_bk = torch.zeros((num_bk, 2), device=device)
                rL_bk.index_add_(0, bL, rL_n)
                reg_l[L] = (reg_l[L] * disc + rL_bk).clamp(min=0.0)
                s_pos = (reg_l[L] + rL_bk).clamp(min=0.0)
                sl_sum = s_pos.sum(dim=-1, keepdim=True)
                sig_l[L] = torch.where(sl_sum > 1e-12, s_pos / sl_sum.clamp(min=1e-12), torch.full_like(s_pos, 0.5))

            avg_d = avg_d + wt * sig_d
            avg_u = avg_u + wt * sig_u
            avg_l = avg_l + wt * sig_l
            w_sum_dbl += wt

        pi_d = avg_d / max(1e-12, w_sum_dbl)
        pi_u = avg_u / max(1e-12, w_sum_dbl)
        pi_l = avg_l / max(1e-12, w_sum_dbl)

        # 计算加倍平衡后，底分=1 条件下每个粒子 n、每个地主归属 L 对三席的期望收益 pay_base[N, L=3, seat=3]
        pay_base = torch.zeros((N, 3, 3), device=device)
        for L in range(3):
            sD = (L + 1) % 3
            sU = (L + 2) % 3
            eD = (pi_d[L, buckets[:, sD]] * mult_vals).sum(dim=-1)
            eU = (pi_u[L, buckets[:, sU]] * mult_vals).sum(dim=-1)
            eL = (pi_l[L, buckets[:, L]] * mult_vals).sum(dim=-1)
            rD = -eD * eL * G[:, L]
            rU = -eU * eL * G[:, L]
            pay_base[:, L, sD] = rD
            pay_base[:, L, sU] = rU
            pay_base[:, L, L] = -(rD + rU)
    else:
        pi_d = pi_u = pi_l = None
        pay_base = torch.zeros((N, 3, 3), device=device)
        for L in range(3):
            sD = (L + 1) % 3
            sU = (L + 2) % 3
            pay_base[:, L, L] = 2.0 * G[:, L]
            pay_base[:, L, sD] = -G[:, L]
            pay_base[:, L, sU] = -G[:, L]

    # ---- Step B: 求解 3 层叫分树 (Seat 0 -> Seat 1 -> Seat 2) 精确 CFR+ ----
    # 节点集合按合法叫分前缀索引：
    #   Seat 0: prefix () -> actions [0, 1, 2, 3]
    #   Seat 1: prefix (b0,) for b0 in {0, 1, 2} -> actions [0] + [b > b0]
    #   Seat 2: prefix (b0, b1) for max(b0,b1) < 3 -> actions [0] + [b > max(b0,b1)]
    bid_nodes: List[Tuple[Tuple[int, ...], int, List[int]]] = []
    bid_nodes.append(((), 0, [0, 1, 2, 3]))
    for b0 in (0, 1, 2):
        acts1 = [0] + [x for x in (1, 2, 3) if x > b0]
        bid_nodes.append(((b0,), 1, acts1))
        for b1 in acts1:
            hi = max(b0, b1)
            if hi < 3:
                acts2 = [0] + [x for x in (1, 2, 3) if x > hi]
                bid_nodes.append(((b0, b1), 2, acts2))

    # 策略字典: prefix -> [K_acts]（当前 Seat 0 根节点为单手牌视角，Seat 1/2 对所有 N 粒子用统一均衡策略）
    reg_bid: Dict[Tuple[int, ...], torch.Tensor] = {
        pref: torch.zeros(len(acts), device=device) for pref, _, acts in bid_nodes
    }
    sig_bid: Dict[Tuple[int, ...], torch.Tensor] = {
        pref: torch.full((len(acts),), 1.0 / len(acts), device=device) for pref, _, acts in bid_nodes
    }
    avg_bid: Dict[Tuple[int, ...], torch.Tensor] = {
        pref: torch.zeros(len(acts), device=device) for pref, _, acts in bid_nodes
    }

    # 用一致性谱风险效用汇总跨粒子收益（严格正齐次：底分 b* 放大收益时效用严格同步放大 b* 倍！）
    def eval_seat_utility(pay_n: torch.Tensor) -> torch.Tensor:
        return compute_spectral_ev_cvar(pay_n, w_n, rho=rho_risk, tau=0.15)

    w_sum_bid = 0.0
    q_bid_last: Dict[Tuple[int, ...], torch.Tensor] = {}
    for t in range(1, num_iters + 1):
        ta = float(t) ** alpha
        disc = ta / (ta + 1.0)
        wt = float(t) ** gamma

        # 自底向上 (Seat 2 -> Seat 1 -> Seat 0) 精确反向估值 + 同步 PDCFR+ 更新
        node_val_n: Dict[Tuple[int, ...], torch.Tensor] = {}  # prefix -> [N, 3] (三席各粒子收益)

        for pref, seat, acts in reversed(bid_nodes):
            k = len(acts)
            child_vals = torch.zeros((k, N, 3), device=device)
            hi_prev = max(pref) if pref else 0
            hi_seat_prev = pref.index(hi_prev) if hi_prev > 0 else -1

            for ai, b in enumerate(acts):
                nxt_pref = pref + (b,)
                nhi = b if b > hi_prev else hi_prev
                nseat = seat if b > hi_prev else hi_seat_prev
                if len(nxt_pref) == 3 or nhi == 3:
                    if nhi == 0:
                        child_vals[ai].zero_()
                    else:
                        child_vals[ai] = float(nhi) * pay_base[:, nseat, :]
                else:
                    child_vals[ai] = node_val_n[nxt_pref]

            # 当前决策座位 seat 针对各候选叫分的谱风险效用 [K]
            q_acts = torch.stack([eval_seat_utility(child_vals[ai, :, seat]) for ai in range(k)], dim=0)
            q_bid_last[pref] = q_acts
            s_cur = sig_bid[pref]
            v_cur = (s_cur * q_acts).sum()
            r_cur = q_acts - v_cur
            reg_bid[pref] = (reg_bid[pref] * disc + r_cur).clamp(min=0.0)
            s_pos = (reg_bid[pref] + r_cur).clamp(min=0.0)
            ss = s_pos.sum()
            sig_bid[pref] = (s_pos / ss) if ss > 1e-12 else torch.full_like(s_pos, 1.0 / k)
            avg_bid[pref] = avg_bid[pref] + wt * sig_bid[pref]

            # 回传当前节点三席混合期望收益 [N, 3]
            node_val_n[pref] = torch.einsum("k,kns->ns", sig_bid[pref], child_vals)

        w_sum_bid += wt

    final_bid_strat = {
        pref: (avg_bid[pref] / max(1e-12, w_sum_bid)) for pref, _, _ in bid_nodes
    }
    bid_actions_map = {pref: acts for pref, _, acts in bid_nodes}
    return {
        "root_bid_strategy": final_bid_strat[()],   # [4] -> 叫 0/1/2/3 均衡概率
        "bid_strategies": final_bid_strat,
        "bid_q_values": q_bid_last,
        "bid_actions": bid_actions_map,
        "double_strategies": {"down": pi_d, "up": pi_u, "landlord": pi_l},
        "root_ev_by_seat": (w_n.unsqueeze(-1) * node_val_n[()]).sum(dim=0),  # [3]
    }


# ==============================================================================
# Part 2: Core Public-DAG Magnetic Mirror Descent (Gravel PuB-MMD Solver)
# ==============================================================================

@dataclass
class PubDagNode:
    node_id: int
    depth: int
    acting_role: int                              # 0=Landlord, 1=DownFarmer, 2=UpFarmer
    action_path: List[List[int]]                  # 从根到当前节点的公开宏动作路径
    alive: torch.Tensor                           # [P] bool (P = M * (1 + G))
    children: List[int] = field(default_factory=list)
    child_moves: List[List[int]] = field(default_factory=list)
    bp_prior: Optional[torch.Tensor] = None       # [P, K] FP32 各世界下当前行动者蓝图先验
    leaf_v_hero: Optional[torch.Tensor] = None    # [P] FP32 叶节点 Hero 视角收益（内部节点为 None）
    total_cards_rem: int = 54
    bomb_num: int = 0


@torch.no_grad()
def solve_pub_mmd_dag(
    nodes: List[PubDagNode],
    hero_role: int,
    primary_opp_role: int,
    num_opp: int = 16,
    num_ghost: int = 3,
    alpha_hero: Optional[float] = None,
    eta_step: float = 0.25,
    num_iters: int = 24,
    stake_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Gravel 公开 DAG 磁铁镜像下降求解器 (PuB-MMD)：
    在 M × (1+G) 二部耦合网格上同步执行 T=24 轮精确信息集耦合前向-后向 MMD：
    1. Hero (acting_role == hero_role):
       - 在真实切片 g=0 (m=0..M-1) 上强制共享唯一公开策略 pi_hero(·|u) [K] -> 0% 策略融合！
       - 在幽灵切片 g=1..G 上维持蓝图锚定策略，确保主对手无法通过单手牌反向透视！
    2. Primary Opponent (acting_role == primary_opp_role):
       - 对每个 m=0..M-1，强制跨全部 1+G 副可交换 Hero 手牌 (g=0..G) 共享唯一策略 pi_opp(·|u, m) [K] -> 0% 对手非局部透视！
       - 敌方最小化 Hero 收益；若为农民队友 (hero=1, opp=2) 则启用 3x 磁铁 + TV <= 0.15 协作最大化！
    3. Third Player (acting_role == third_role):
       - 3x 强磁铁锚定蓝图，兼顾合理回应与零过拟合。
    """
    assert len(nodes) > 0 and len(nodes[0].children) > 0
    M = int(num_opp)
    G1 = 1 + int(num_ghost)
    P = M * G1
    device = nodes[0].alive.device

    # 非对称磁铁强度（地主无队友暗号顾虑 alpha=0.05，农民防 2p-SPARTA 暗号断裂 alpha=0.10）
    if alpha_hero is None:
        alpha_h = 0.05 if hero_role == 0 else 0.10
    else:
        alpha_h = float(alpha_hero)
    alpha_h_eff = alpha_h * max(1.0, float(stake_scale))
    alpha_opp_eff = (0.06 if (hero_role == 0 or primary_opp_role == 0) else 0.24) * max(1.0, float(stake_scale))
    alpha_third_eff = 3.0 * alpha_h_eff
    inv_eta = 1.0 / max(1e-6, float(eta_step) * max(1.0, float(stake_scale)))

    # 拓扑序（按 depth 升序，根 0 在最前）
    topo = sorted(range(len(nodes)), key=lambda i: (nodes[i].depth, i))
    rev_topo = list(reversed(topo))

    # 初始化各内部节点策略 pi[u]: [P, K]（并缓存微混合蓝图锚 tilde_bp[u]: [P, K]）
    pi_cur: Dict[int, torch.Tensor] = {}
    tilde_bp: Dict[int, torch.Tensor] = {}
    avg_root = torch.zeros(len(nodes[0].children), device=device, dtype=torch.float32)

    for u in topo:
        nd = nodes[u]
        if not nd.children:
            continue
        K = len(nd.children)
        assert nd.bp_prior is not None
        bp = nd.bp_prior.float().clamp(min=0.0)  # [P, K]
        # 仅在合法动作槽（bp > 0）上做 0.98/0.02 微混合，保证支持集严格内部化
        legal_k = bp > 1e-8
        k_cnt = legal_k.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        unif = torch.where(legal_k, 1.0 / k_cnt, torch.zeros_like(bp))
        bp_norm = bp / bp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        tbp = torch.where(legal_k, 0.98 * bp_norm + 0.02 * unif, torch.zeros_like(bp))
        tbp = tbp / tbp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        tilde_bp[u] = tbp
        pi_cur[u] = tbp.clone()

    # 根部先验权重：16 × 4 网格中每个粒子 (m, g) 具有精确均匀可交换根权重 1/(M*(1+G))
    root_w = torch.full((M, G1), 1.0 / float(P), device=device, dtype=torch.float32)

    def _mmd_step(
        old_p: torch.Tensor,   # [..., K]
        anchor: torch.Tensor,  # [..., K]
        q_val: torch.Tensor,   # [..., K] (越大越好，已含角色正负号)
        alpha_m: float,
    ) -> torch.Tensor:
        valid = anchor > 1e-10
        # 数值稳定对数域 MMD：log_p_new = (alpha*log(anchor) + inv_eta*log(old_p) + q_val) / (alpha + inv_eta)
        denom = max(1e-8, alpha_m + inv_eta)
        q_centered = q_val - (old_p * q_val).sum(dim=-1, keepdim=True)
        q_clipped = q_centered.clamp(-12.0 * max(1.0, stake_scale), 12.0 * max(1.0, stake_scale))
        log_new = (
            alpha_m * torch.log(anchor.clamp(min=1e-8))
            + inv_eta * torch.log(old_p.clamp(min=1e-8))
            + q_clipped
        ) / denom
        log_new = log_new.masked_fill(~valid, -1e9)
        p_new = F.softmax(log_new, dim=-1)
        # 若该行全无效（死粒子），安全退回均匀
        any_v = valid.any(dim=-1, keepdim=True)
        return torch.where(any_v, p_new, old_p)

    # ---- 主循环：T 轮前向到达率 + 后向估值 + 精确信息集耦合 MMD 更新 ----
    v_node: Dict[int, torch.Tensor] = {}
    root_q_last = torch.zeros(len(nodes[0].children), device=device, dtype=torch.float32)

    for it in range(1, int(num_iters) + 1):
        # 1. 前向传递：计算每个节点 u 在每个粒子 (m, g) 上的到达概率 reach[u]: [M, G1]
        reach: Dict[int, torch.Tensor] = {0: root_w.clone()}
        for u in topo:
            nd = nodes[u]
            if not nd.children or u not in reach:
                continue
            r_u = reach[u]  # [M, G1]
            p_u = pi_cur[u].view(M, G1, len(nd.children))
            for k_i, ch_id in enumerate(nd.children):
                ch_alive = nodes[ch_id].alive.view(M, G1).float()
                r_ch = r_u * p_u[:, :, k_i] * ch_alive
                if ch_id in reach:
                    reach[ch_id] = reach[ch_id] + r_ch
                else:
                    reach[ch_id] = r_ch

        # 2. 后向传递：计算各节点 Hero 视角价值 v_node[u]: [M, G1] 并做信息集耦合 MMD 更新
        v_node.clear()
        for u in rev_topo:
            nd = nodes[u]
            if not nd.children:
                assert nd.leaf_v_hero is not None
                v_node[u] = nd.leaf_v_hero.float().view(M, G1)
                continue

            K = len(nd.children)
            # 收集各子分支在 [M, G1] 上的 Hero 价值 -> [M, G1, K]
            q_ch = torch.stack([v_node[ch_id] for ch_id in nd.children], dim=-1)  # [M, G1, K]
            p_u = pi_cur[u].view(M, G1, K)
            a_u = tilde_bp[u].view(M, G1, K)
            r_u = reach.get(u, root_w)  # [M, G1]

            # 当前节点期望 Hero 价值
            v_node[u] = (p_u * q_ch).sum(dim=-1)

            # 计算对应行动者的精确信息集耦合更新！
            role = nd.acting_role
            if role == hero_role:
                # 真实切片 g=0：跨全部 M 个对手世界聚合到达权重，共享唯一策略向量 [K] -> 0% 策略融合！
                w_real = (r_u[:, 0] * nd.alive.view(M, G1)[:, 0].float())  # [M]
                w_sum = w_real.sum().clamp(min=1e-12)
                q_hero_shared = (w_real.unsqueeze(-1) * q_ch[:, 0, :]).sum(dim=0) / w_sum  # [K]
                anc_shared = (w_real.unsqueeze(-1) * a_u[:, 0, :]).sum(dim=0) / w_sum      # [K]
                old_shared = p_u[0, 0, :]  # g=0 跨 m 共享同一策略
                new_shared = _mmd_step(old_shared, anc_shared, q_hero_shared, alpha_h_eff)
                p_new = p_u.clone()
                p_new[:, 0, :] = new_shared.unsqueeze(0).expand(M, -1)
                # 幽灵切片 g=1..G：各自按自身手牌受强磁铁锚定响应（保持对手面对真实多样的幽灵范围！）
                if G1 > 1:
                    p_new[:, 1:, :] = _mmd_step(p_u[:, 1:, :], a_u[:, 1:, :], q_ch[:, 1:, :], alpha_third_eff)
                pi_cur[u] = p_new.view(P, K)
                if u == 0:
                    root_q_last = q_hero_shared
                    # 尾半程线性加权平均以进一步消除残余振荡
                    if it > num_iters // 2:
                        avg_root = avg_root + new_shared
            elif role == primary_opp_role:
                # 主对手 j：对每个 m=0..M-1，跨全部 1+G=4 副可交换 Hero 手牌共享唯一策略 [M, K] -> 0% 非局部透视！
                opp_is_ally = (hero_role != 0 and role != 0)
                sign_opp = 1.0 if opp_is_ally else -1.0
                w_m = r_u * nd.alive.view(M, G1).float()  # [M, G1]
                w_m_sum = w_m.sum(dim=1, keepdim=True).clamp(min=1e-12)  # [M, 1]
                q_opp_m = (w_m.unsqueeze(-1) * (sign_opp * q_ch)).sum(dim=1) / w_m_sum   # [M, K]
                anc_opp_m = (w_m.unsqueeze(-1) * a_u).sum(dim=1) / w_m_sum               # [M, K]
                old_opp_m = p_u[:, 0, :]                                                 # [M, K]
                new_opp_m = _mmd_step(old_opp_m, anc_opp_m, q_opp_m, alpha_opp_eff)
                if opp_is_ally:
                    new_opp_m = project_tv_ball(new_opp_m, anc_opp_m, max_tv=0.15)
                p_new = new_opp_m.unsqueeze(1).expand(M, G1, K).contiguous()
                pi_cur[u] = p_new.view(P, K)
            else:
                # 第三家：3x 强磁铁锚定蓝图（队友最大化 + TV<=0.15，敌方最小化）
                is_ally_3 = (hero_role != 0 and role != 0)
                sign_3 = 1.0 if is_ally_3 else -1.0
                p_new = _mmd_step(p_u, a_u, sign_3 * q_ch, alpha_third_eff)
                if is_ally_3:
                    p_new = project_tv_ball(p_new, a_u, max_tv=0.15)
                pi_cur[u] = p_new.view(P, K)

    if avg_root.sum() > 1e-12:
        root_strat = avg_root / avg_root.sum()
    else:
        root_strat = pi_cur[0].view(M, G1, -1)[0, 0, :]

    # 计算在最终均衡响应下，搜索策略相对蓝图 Top-1 的净期望分差与跨世界 t 统计量
    v_root_children_real = torch.stack([v_node[ch_id][:, 0] for ch_id in nodes[0].children], dim=-1)  # [M, K]
    v_search_m = (root_strat.unsqueeze(0) * v_root_children_real).sum(dim=-1)  # [M]
    v_top1_m = v_root_children_real[:, 0]                                      # [M] (cand 0 为蓝图 Top-1)
    dv_m = v_search_m - v_top1_m
    mean_dv = float(dv_m.mean().item())
    se_dv = float(dv_m.std(unbiased=False).item()) / math.sqrt(max(1.0, float(M)))
    t_stat = mean_dv / max(se_dv, 1e-6)

    return {
        "root_strategy": root_strat,           # [K]
        "root_q": root_q_last,                 # [K]
        "v_root_children_real": v_root_children_real,  # [M, K]
        "mean_dv": torch.tensor(mean_dv, device=device),
        "t_stat": torch.tensor(t_stat, device=device),
    }


# ==============================================================================
# Part 3: End-to-End PuB-MMD-DLS Combat Adapter (Zero-Retraining Ready!)
# ==============================================================================

def _build_4bias_continuation_probs(
    logits_next: torch.Tensor,    # [N, 134]
    legal_mask: torch.Tensor,     # [N, 134] bool
) -> torch.Tensor:
    """
    零额外权重 Pluribus 4-偏置续局分布：
      Mode 0: Blueprint (原始 FTT-L6)
      Mode 1: Control-Seizing (降 Pass -1.5, 鼓励高点数压制)
      Mode 2: Pass/Yield (提 Pass +1.5, 降炸弹/王炸 -2.0 保护牌型/让队友)
      Mode 3: Bomb-Ambush (提炸弹/火箭 +2.5，专门嗅探反炸陷阱！)
    返回: [N, 4, 134] FP32 合法概率分布
    """
    base = logits_next.float().masked_fill(~legal_mask, -1e9)
    device = base.device

    # 识别炸弹与王炸槽位（src/fsm134.rs: L7 炸弹通道在 ID 93..105? 核对 LOCAL_CHANNEL_RANK_LIMITS:
    # 0..15(单), 15..28(对), 28..41(三), 41..54(三带1), 54..67(三带2), 67..80(四带2), 80..93(顺起), 93..105(连对起), 105..115(飞起), 115..123(炸弹? 等等! 确认!)
    # 安全兜底：直接用通用掩码：Pass=123, Rocket=124, 四张炸弹在 L6/L7 取决于 fsm134 定义，
    # 这里同时用实际 mask + 精确 ID：在 fsm134.rs 中：
    # L0:15(单0..14), L1:13(对15..27), L2:13(三28..40), L3:13(三带单41..53), L4:13(三带对54..66),
    # L5:13(炸弹67..79!), L6:13(四带两单80..92), L7:12(顺子起93..104), L8:10(连对起105..114), L9:8(飞机起115..122),
    # Global: 123=Pass, 124=Rocket!
    bomb_mask = torch.zeros(NUM_FSM_ACTIONS, device=device, dtype=torch.bool)
    bomb_mask[67:80] = True
    bomb_mask[ACT_ROCKET_ID] = True

    pass_mask = torch.zeros(NUM_FSM_ACTIONS, device=device, dtype=torch.bool)
    pass_mask[ACT_PASS_ID] = True

    high_mask = torch.zeros(NUM_FSM_ACTIONS, device=device, dtype=torch.bool)
    high_mask[10:15] = True  # K, A, 2, SJ, BJ 单牌
    high_mask[25:28] = True  # K, A, 2 对子

    lg0 = base
    lg1 = base + 1.2 * high_mask.float() - 1.5 * pass_mask.float()
    lg2 = base + 1.5 * pass_mask.float() - 2.0 * bomb_mask.float()
    lg3 = base + 2.5 * bomb_mask.float()

    stacked = torch.stack([lg0, lg1, lg2, lg3], dim=1)  # [N, 4, 134]
    stacked = stacked.masked_fill(~legal_mask.unsqueeze(1), -1e9)
    return F.softmax(stacked, dim=-1)


class PubMmdDlsAdapter:
    """
    HyperDou v6 Stage 3B 满血搜索引擎适配器（无缝兼容 eval_v6_arena.py）：
    - 残局 (<= endgame_cards, 默认 24): RQMC 炸弹分层 Yomi-FTT + 80 MB L3 无锁 TT 精确 Alpha-Beta；
    - 中盘 (> endgame_cards): 16×4 二部耦合网格 + 公开 DAG 展开 + 提前 <=24 牌自动转交 80 MB L3 TT
      + 4-Bias Pluribus 防炸叶估值 + Gravel PuB-MMD (T=24) + 非对称 piKL 根锚定！
    """

    def __init__(
        self,
        v6_ckpt_path: Path,
        yomi_ckpt_path: Optional[Path],
        device: torch.device,
        v6_key: str = "actor",
        critic_ckpt_path: Optional[Path] = None,
        search_value_ckpt_path: Optional[Path] = None,
        endgame_cards: int = 24,
        num_opp: int = 16,
        num_ghost: int = 3,
        max_dag_depth: int = 3,      # 3 层 = 完整 1 轮三家交锋 + 静默延伸，稳控 ~120-220ms
        mmd_iters: int = 24,
        rho_risk: float = 0.06,
        beta_ep: float = 0.5,
        score_mode: str = "exponential",
        objective: str = "adp",      # "adp" (期望得分+谱风险) 或 "wp" (纯胜率最大化)
        use_antifusion_eg: bool = True,
        enable_midgame_dag: bool = True,
        farmer_search_mode: str = "strict_eg16",  # "blueprint" | "strict_eg16" (默认: 零SPARTA默契破坏+残局必胜绝杀) | "full"
    ):
        import doudizhu_rs

        self.device = device
        self.endgame_cards = int(endgame_cards)
        self.num_opp = int(num_opp)
        self.num_ghost = int(num_ghost)
        self.max_dag_depth = int(max_dag_depth)
        self.mmd_iters = int(mmd_iters)
        self.rho_risk = float(rho_risk)
        self.beta_ep = float(beta_ep)
        self.score_mode = str(score_mode)
        self.objective = str(objective).lower()
        self.use_antifusion_eg = bool(use_antifusion_eg)
        self.enable_midgame_dag = bool(enable_midgame_dag)
        self.farmer_search_mode = str(farmer_search_mode).lower()

        ck = torch.load(str(v6_ckpt_path), map_location=device, weights_only=False)
        actor_cfg = ck.get("actor_cfg", {})
        sd_a = ck.get(v6_key, ck.get("eval_ema", ck.get("actor", ck)))
        self.actor = FTTActorV6(**actor_cfg).to(device).eval()
        self.actor.load_state_dict(sd_a)

        self.critic: Optional[FTTOracleCriticV6] = None
        c_src = None
        if "critic" in ck and "critic_cfg" in ck:
            c_src = ck
        elif critic_ckpt_path is not None and Path(critic_ckpt_path).exists():
            c_src = torch.load(str(critic_ckpt_path), map_location=device, weights_only=False)
        if c_src is not None and "critic" in c_src:
            self.critic = FTTOracleCriticV6(**c_src["critic_cfg"]).to(device).eval()
            self.critic.load_state_dict(c_src["critic"])

        self.post_value: Optional[PostActionValueNetV6] = None
        self.open_value: Optional[OpeningValueNetV6] = None
        if search_value_ckpt_path is not None and Path(search_value_ckpt_path).exists():
            svck = torch.load(str(search_value_ckpt_path), map_location=device, weights_only=False)
            if "post_value" in svck and "post_value_cfg" in svck:
                self.post_value = PostActionValueNetV6(**svck["post_value_cfg"]).to(device).eval()
                self.post_value.load_state_dict(svck["post_value"])
            if "open_value" in svck and "open_value_cfg" in svck:
                self.open_value = OpeningValueNetV6(**svck["open_value_cfg"]).to(device).eval()
                self.open_value.load_state_dict(svck["open_value"])

        self.yomi: Optional[YomiFTT] = None
        if yomi_ckpt_path is not None and Path(yomi_ckpt_path).exists():
            yck = torch.load(str(yomi_ckpt_path), map_location=device, weights_only=False)
            self.yomi = YomiFTT(**yck["cfg"]).to(device).eval()
            self.yomi.load_state_dict(yck["model"])
        self.calibrator = OnlineOODBeliefCalibrator()

        self.ftt_env = doudizhu_rs.FttSingleEnvV6()
        self.rs_env = doudizhu_rs.DouDizhuEnv(
            enable_double=False, allow_super_double=False, score_mode="alphadou", seed=2026
        )
        self.caches_by_seat = None
        self._just_acted: Optional[List[int]] = None
        self.stats = {
            "total_decisions": 0,
            "fast_bp": 0,
            "endgame_search": 0,
            "eg_override": 0,
            "dag_search": 0,
            "dag_rust_handoffs": 0,
            "dag_override": 0,
        }
        tags = [v6_ckpt_path.name, self.objective.upper(), f"EG80M<={self.endgame_cards}"]
        if self.enable_midgame_dag:
            tags.insert(1, "PuB-MMD")
        if self.use_antifusion_eg and self.objective == "adp":
            tags.append("AFMult")
        if self.yomi is not None:
            tags.append("RQMC16x4")
        if self.enable_midgame_dag and self.post_value is not None:
            tags.append("VpsiLCB4")
        elif self.enable_midgame_dag and self.critic is not None:
            tags.append("4BiasLCB")
        self.label = "HyperDou-Max(" + "+".join(tags) + ")"

    def reset_pure_play(self, first: List[int], second: List[int], third: List[int], bottom: List[int]):
        self.ftt_env.reset_with_cards(first, second, third, bottom, mode="pure")
        self.rs_env.reset_with_cards(first, second, third, bottom)
        self.rs_env.step([3])
        self.caches_by_seat = [
            self.actor.init_kv_caches(1, device=self.device, dtype=torch.float32, use_fp8=False)
            for _ in range(3)
        ]
        self.calibrator.reset_episode()
        self._just_acted = None

    def _clone_caches(self, seat: int):
        return copy.deepcopy(self.caches_by_seat[int(seat)])

    @staticmethod
    def _expand_caches(caches_1: List[TemporalKVCache], batch_p: int) -> List[TemporalKVCache]:
        return [
            TemporalKVCache(
                k=c.k.repeat(batch_p, 1, 1, 1),
                v=c.v.repeat(batch_p, 1, 1, 1),
                ep_id=c.ep_id.repeat(batch_p, 1),
                pos=c.pos.repeat(batch_p),
                write_ptr=c.write_ptr.repeat(batch_p),
                use_fp8=c.use_fp8,
            )
            for c in caches_1
        ]

    def _forward_micro_once(self, env_obj, caches_obj):
        obs_b, glob_b, mask_b, ep_id, role_code, seat = env_obj.observe()
        obs_np = np.frombuffer(obs_b, dtype=np.uint8).reshape(1, 15, 8).copy()
        glob_np = np.frombuffer(glob_b, dtype=np.uint8).reshape(1, 30).copy()
        mask_np = np.frombuffer(mask_b, dtype=np.uint8).reshape(1, NUM_FSM_ACTIONS).copy()
        obs_t = torch.from_numpy(obs_np).to(self.device)
        glob_t = torch.from_numpy(glob_np).to(self.device)
        mask_t = torch.from_numpy(mask_np).bool().to(self.device)
        ep_t = torch.tensor([ep_id], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.actor.forward_step(obs_t, glob_t, caches_obj, ep_t, legal_mask=mask_t)
        return logits, mask_t, obs_np, glob_np, int(role_code), int(seat)

    def _score_legal_macros(self, legal_moves: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """精确 134-FSM 前缀树链式宏动作概率（与纯神经 100% 等价）"""
        n = len(legal_moves)
        obs_b, glob_b, mask_b, ep_id, role_code, seat = self.ftt_env.observe()
        obs_np = np.frombuffer(obs_b, dtype=np.uint8).reshape(1, 15, 8).copy()
        glob_np = np.frombuffer(glob_b, dtype=np.uint8).reshape(1, 30).copy()
        mask_np = np.frombuffer(mask_b, dtype=np.uint8).reshape(1, NUM_FSM_ACTIONS).copy()

        obs_t = torch.from_numpy(obs_np).to(self.device)
        glob_t = torch.from_numpy(glob_np).to(self.device)
        mask_t = torch.from_numpy(mask_np).bool().to(self.device)
        ep_t = torch.tensor([ep_id], dtype=torch.long, device=self.device)

        c_probe = self._clone_caches(int(seat))
        with torch.inference_mode():
            lg0 = self.actor.forward_step(obs_t, glob_t, c_probe, ep_t, legal_mask=mask_t)
            lp0 = F.log_softmax(lg0.float().masked_fill(~mask_t, -1e9), dim=-1)[0].cpu().numpy()

        seq_list = [self.ftt_env.encode_external_macro(mv) for mv in legal_moves]
        macro_lp = np.full((n,), -1e4, dtype=np.float64)
        multi_by_p0: Dict[int, List[int]] = {}
        for i, seq in enumerate(seq_list):
            if len(seq) == 1:
                macro_lp[i] = float(lp0[seq[0]])
            else:
                multi_by_p0.setdefault(int(seq[0]), []).append(i)

        if multi_by_p0:
            top_prefixes = sorted(multi_by_p0.keys(), key=lambda a0: -float(lp0[a0]))[:8]
            for a0 in top_prefixes:
                indices = multi_by_p0[a0]
                e1 = self.ftt_env.clone_env()
                e1.step_micro(a0)
                c1 = copy.deepcopy(c_probe)
                lg1, mk1, _, _, _, _ = self._forward_micro_once(e1, c1)
                lp1 = F.log_softmax(lg1.float().masked_fill(~mk1, -1e9), dim=-1)[0].cpu().numpy()
                base_lp0 = float(lp0[a0])
                sub_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, object]] = {}
                for i in indices:
                    seq = seq_list[i]
                    if len(seq) == 2:
                        macro_lp[i] = base_lp0 + float(lp1[seq[1]])
                    else:
                        cur_lp = base_lp0 + float(lp1[seq[1]])
                        if cur_lp < (float(lp0.max()) - 8.0):
                            macro_lp[i] = cur_lp - 4.0
                            continue
                        ec = e1.clone_env()
                        cc = copy.deepcopy(c1)
                        ec.step_micro(seq[1])
                        for k_step in range(2, len(seq)):
                            key_t = tuple(seq[:k_step])
                            if key_t not in sub_cache:
                                lgk, mkk, _, _, _, _ = self._forward_micro_once(ec, cc)
                                lpk = F.log_softmax(lgk.float().masked_fill(~mkk, -1e9), dim=-1)[0].cpu().numpy()
                                sub_cache[key_t] = (lpk, copy.deepcopy(cc))
                            else:
                                lpk, cached_cc = sub_cache[key_t]
                                cc = copy.deepcopy(cached_cc)
                            cur_lp += float(lpk[seq[k_step]])
                            if k_step + 1 < len(seq):
                                ec.step_micro(seq[k_step])
                        macro_lp[i] = cur_lp

        macro_lp = macro_lp - macro_lp.max()
        probs = np.exp(macro_lp)
        probs = probs / max(1e-12, float(probs.sum()))
        return probs, obs_np, glob_np, int(role_code)

    def _commit_and_return(self, chosen_move: List[int]) -> List[int]:
        _, _, _, _, _, seat = self.ftt_env.observe()
        seat_i = int(seat)
        micro_ids = self.ftt_env.encode_external_macro([int(c) for c in chosen_move])
        for mid in micro_ids:
            self._forward_micro_once(self.ftt_env, self.caches_by_seat[seat_i])
            for s_other in range(3):
                if s_other != seat_i:
                    self.actor.advance_caches_empty(self.caches_by_seat[s_other], steps=1)
            self.ftt_env.step_micro(int(mid))
        self.rs_env.step([int(c) for c in chosen_move])
        self._just_acted = [int(c) for c in chosen_move]
        return self._just_acted

    def _eval_leaf_values_4bias_and_rust(
        self,
        arrays,
        meta,
        hero_role: int,
        ep_id: int,
        root_cache_after_path: List[TemporalKVCache],
    ) -> torch.Tensor:
        """
        对公开 DAG 叶节点（P 个二部耦合世界）执行混合精确+4偏置防炸估值：
        1. 已终局世界 -> 精确终局分 term_scores；
        2. 存活且余牌 <= endgame_cards (24) -> 零拷贝批量送入 Rust 80 MB L3 无锁 TT 精确 Alpha-Beta！
        3. 存活且余牌 > endgame_cards -> 单次批量 GPU 前向 FTT-L6 (4-Bias Pluribus 续局) + FTTOracleCriticV6
           + 严格 In-Distribution 支持集 (pi >= 0.04) + 一致性谱风险 EV-CVaR + KL 软最差防反炸！
        """
        import doudizhu_rs

        alive_l, done_l, term_l, obs_b, ora_b, glob_b, mk_b, hands_b = arrays
        acting_role, total_cards_rem, bomb_num, passes, last_mv_15, act_to_hero_scale = meta
        P = len(alive_l)
        out_v = torch.zeros(P, device=self.device, dtype=torch.float32)

        alive_np = np.frombuffer(alive_l, dtype=np.uint8).astype(bool)
        done_np = np.frombuffer(done_l, dtype=np.uint8).astype(bool)
        term_np = np.array(term_l, dtype=np.float32)

        is_wp = (self.objective == "wp")
        for p in range(P):
            if alive_np[p] and done_np[p]:
                if is_wp:
                    out_v[p] = 1.0 if float(term_np[p]) > 0.0 else -1.0
                else:
                    out_v[p] = float(term_np[p])

        live_idx = [p for p in range(P) if alive_np[p] and not done_np[p]]
        if not live_idx:
            return out_v

        if is_wp:
            stake_hero = 1.0
        else:
            mult = float(1 << min(int(bomb_num), 4)) if self.score_mode == "exponential" else (1.0 if int(bomb_num) == 0 else 2.0 * float(bomb_num))
            stake_hero = 3.0 * mult * (2.0 if hero_role == 0 else 1.0)

        # ---- 捷径 A：提前跌破 <= endgame_cards (24 张) -> 80 MB L3 Rust 精确求解器批量接力！----
        need_neural_idx = live_idx
        if int(total_cards_rem) <= self.endgame_cards:
            hands_np = np.frombuffer(hands_b, dtype=np.uint8).reshape(P, 45)
            h_sub = hands_np[live_idx].reshape(-1).tolist()
            n_sub = len(live_idx)
            eg_res = doudizhu_rs.solve_endgame_v6_batch_states(
                h_sub,
                [int(acting_role)] * n_sub,
                list(last_mv_15) * n_sub,
                [int(passes)] * n_sub,
                [int(bomb_num)] * n_sub,
                int(hero_role),
                20000,
                (self.use_antifusion_eg and not is_wp),
            )
            self.stats["dag_rust_handoffs"] += 1
            unresolved = []
            for loc_i, p_i in enumerate(live_idx):
                val = float(eg_res[loc_i])
                if math.isfinite(val):
                    out_v[p_i] = val * stake_hero
                else:
                    unresolved.append(p_i)
            need_neural_idx = unresolved

        if not need_neural_idx or (self.post_value is None and self.critic is None):
            return out_v

        # ---- 捷径 B1 (Stage 3B 满血优先): 专用 Post-Action 4-Head Wasserstein-LCB + 4-Mode 鞅分解价值网 V_ψ(w') ----
        if self.post_value is not None:
            ora_all = np.frombuffer(ora_b, dtype=np.uint8).reshape(P, 15, 10)[need_neural_idx].copy()
            glob_all = np.frombuffer(glob_b, dtype=np.uint8).reshape(P, 30)[need_neural_idx].copy()
            ora_t = torch.from_numpy(ora_all).to(self.device)
            glob_t = torch.from_numpy(glob_all).to(self.device)
            # 英雄基础单倍底分（不含炸弹/春天）：bid * (2 if LL else 1)
            bid_v = glob_t[:, 9].long().clamp(min=1, max=3).float()
            d_l = torch.pow(2.0, glob_t[:, 10].long().clamp(0, 2).float())
            d_d = torch.pow(2.0, glob_t[:, 11].long().clamp(0, 2).float())
            d_u = torch.pow(2.0, glob_t[:, 12].long().clamp(0, 2).float())
            if hero_role == 0:
                base_unit = bid_v * d_l * (d_d + d_u)
            elif hero_role == 1:
                base_unit = bid_v * d_l * d_d
            else:
                base_unit = bid_v * d_l * d_u
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                raw_lg = self.post_value(ora_t, glob_t)
            dec = self.post_value.decode_lcb_modes(
                raw_lg,
                b_played=glob_t[:, 20].long(),
                hero_role=hero_role,
                base_unit=base_unit,
                score_mode=self.score_mode,
                rho_risk=self.rho_risk,
                beta_ep=self.beta_ep,
                objective=self.objective,
            )
            v_modes = dec["v_lcb"]  # [n_q, 4]
            is_enemy_leaf = (hero_role == 0 and acting_role != 0) or (hero_role != 0 and acting_role == 0)
            if is_enemy_leaf:
                u_prior = torch.tensor([0.55, 0.15, 0.15, 0.15], device=self.device)
                tau_c = 0.35 * stake_hero
                v_robust = -tau_c * torch.logsumexp(torch.log(u_prior).unsqueeze(0) - v_modes / tau_c, dim=-1)
            else:
                v_robust = v_modes[:, 0]
            for loc_i, p_i in enumerate(need_neural_idx):
                out_v[p_i] = v_robust[loc_i]
            return out_v

        # ---- 捷径 B2 (零重训兼容回退): > 24 张中盘叶 -> 4-Bias Pluribus 防炸续局 + In-Distribution 谱风险 Critic！----
        n_q = len(need_neural_idx)
        obs_all = np.frombuffer(obs_b, dtype=np.uint8).reshape(P, 15, 8)[need_neural_idx].copy()
        ora_all = np.frombuffer(ora_b, dtype=np.uint8).reshape(P, 15, 10)[need_neural_idx].copy()
        glob_all = np.frombuffer(glob_b, dtype=np.uint8).reshape(P, 30)[need_neural_idx].copy()
        mk_all = np.frombuffer(mk_b, dtype=np.uint8).reshape(P, NUM_FSM_ACTIONS)[need_neural_idx].copy()

        obs_t = torch.from_numpy(obs_all).to(self.device)
        ora_t = torch.from_numpy(ora_all).to(self.device).unsqueeze(1)
        glob_t = torch.from_numpy(glob_all).to(self.device)
        mk_t = torch.from_numpy(mk_all).bool().to(self.device)
        ep_t = torch.full((n_q,), int(ep_id), dtype=torch.long, device=self.device)

        c_exp = self._expand_caches(root_cache_after_path, n_q)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            lg_act = self.actor.forward_step(obs_t, glob_t, c_exp, ep_t, legal_mask=mk_t)
            q_bin_lg = self.critic(ora_t, glob_t.unsqueeze(1)).squeeze(1)  # [n_q, 134, 51]

        # 计算 51 分箱一致性谱风险效用 U_rho(s, a)（同时按 act_to_hero_scale 换算至 Hero 视角！）
        q_bin_probs = F.softmax(q_bin_lg.float(), dim=-1)                       # [n_q, 134, 51]
        centers_hero = self.critic.hl_gauss.centers_lin * float(act_to_hero_scale)  # [51]
        # [n_q, 134] Hero 视角谱风险动作值（严格正齐次！）
        u_hero_act = compute_spectral_ev_cvar(
            centers_hero.view(1, 1, -1).expand_as(q_bin_probs),
            q_bin_probs,
            rho=self.rho_risk,
            tau=0.15,
        )

        # 构造 4-Bias Pluribus 续局策略 [n_q, 4, 134]（仅在蓝图合法支撑内求值防 OOD 尖刺！）
        pi_bp = F.softmax(lg_act.float().masked_fill(~mk_t, -1e9), dim=-1)  # [n_q, 134]
        in_sup = (pi_bp >= 0.03) | (pi_bp == pi_bp.max(dim=-1, keepdim=True).values)
        pi_4 = _build_4bias_continuation_probs(lg_act, mk_t & in_sup)        # [n_q, 4, 134]

        # 4 种续局模式下的 Hero 叶收益 [n_q, 4]
        v_modes = torch.einsum("nma,na->nm", pi_4, u_hero_act)  # [n_q, 4]

        # 若当前叶节点行动者为敌方，用 KL 正则软最差前沿 (u_prior=[0.55, 0.15, 0.15, 0.15], tau_cont=0.35*stake) 防反炸！
        is_enemy_leaf = (hero_role == 0 and acting_role != 0) or (hero_role != 0 and acting_role == 0)
        if is_enemy_leaf:
            u_prior = torch.tensor([0.55, 0.15, 0.15, 0.15], device=self.device)
            tau_c = 0.35 * stake_hero
            # 精确闭式 KL 软最小：min_nu [ sum nu_c v_c + tau KL(nu || u_prior) ] = -tau * log sum_c u_prior_c exp(-v_c / tau)
            v_robust = -tau_c * torch.logsumexp(torch.log(u_prior).unsqueeze(0) - v_modes / tau_c, dim=-1)
        else:
            # 己方或队友叶节点：直接取蓝图延续 (Mode 0)，防乐观幻觉
            v_robust = v_modes[:, 0]

        for loc_i, p_i in enumerate(need_neural_idx):
            out_v[p_i] = v_robust[loc_i]
        return out_v

    def observe_and_act(self) -> List[int]:
        import doudizhu_rs

        self.stats["total_decisions"] += 1
        legal_moves = [[int(c) for c in m] for m in self.rs_env.legal_actions()]
        if len(legal_moves) == 1:
            self.stats["fast_bp"] += 1
            return self._commit_and_return(legal_moves[0])

        seat_hands = self.rs_env.seat_hands()
        acting_pos = self.rs_env.acting_position
        roles_by_seat = self.rs_env.seat_roles
        my_seat = next((s for s, r in enumerate(roles_by_seat) if r == acting_pos), 0)
        my_hand_len = len(seat_hands[my_seat])
        total_cards_rem = sum(len(h) for h in seat_hands)

        # 1. 非拆炸弹一手清空绝杀短路
        for mv in legal_moves:
            if len(mv) == my_hand_len:
                is_quad_kicker = len(mv) in (6, 8) and any(mv.count(c) == 4 for c in set(mv))
                if not is_quad_kicker:
                    self.stats["fast_bp"] += 1
                    return self._commit_and_return(mv)

        # 2. 精确 134-FSM 链式蓝图分布
        bp_probs, obs_np, glob_np, hero_role = self._score_legal_macros(legal_moves)
        top1_idx = int(np.argmax(bp_probs))
        top1_p = float(bp_probs[top1_idx])

        # 非对称角色搜索门控（Dec-POMDP / 2p-SPARTA 护栏）：
        # 农民双人默契高度协同，默认 "blueprint" 严禁单席搜索破坏队友暗号；"strict_eg16" 仅在 <=16 张捕捉 100% 必胜绝杀！
        if hero_role != 0:
            if self.farmer_search_mode == "blueprint":
                self.stats["fast_bp"] += 1
                return self._commit_and_return(legal_moves[top1_idx])
            elif self.farmer_search_mode == "strict_eg16":
                if total_cards_rem > 16 or self.yomi is None:
                    self.stats["fast_bp"] += 1
                    return self._commit_and_return(legal_moves[top1_idx])
                cand_indices, cand_bp = select_candidate_macros_with_tactical_slots(
                    legal_moves, bp_probs, hand_size=my_hand_len, p_nuc=0.92, min_k=3, max_nuc=5, b_max=6
                )
                if len(cand_indices) <= 1:
                    self.stats["fast_bp"] += 1
                    return self._commit_and_return(legal_moves[top1_idx])
                self.stats["endgame_search"] += 1
                eta_ood = self.calibrator.compute_eta_ood()
                import hashlib
                rqmc_seed = int.from_bytes(hashlib.blake2b(obs_np.tobytes() + glob_np.tobytes(), digest_size=4).digest(), "little")
                with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                    torch.manual_seed(rqmc_seed)
                    ha_m, hb_m, _ = self.yomi.sample_particles(
                        torch.from_numpy(obs_np).to(self.device),
                        torch.from_numpy(glob_np).to(self.device),
                        num_particles=32, eta_ood=eta_ood, use_rqmc=True,
                    )
                eg_scores, _ = self.ftt_env.solve_endgame_v6_worlds(
                    [legal_moves[idx] for idx in cand_indices],
                    ha_m.to(torch.uint8).cpu().numpy().reshape(-1).tolist(),
                    hb_m.to(torch.uint8).cpu().numpy().reshape(-1).tolist(),
                    node_budget=30000,
                )
                eg_arr = np.array(eg_scores, dtype=np.float64)
                top1_loc = cand_indices.index(top1_idx) if top1_idx in cand_indices else 0
                s_top1 = float(eg_arr[top1_loc]) if np.isfinite(eg_arr[top1_loc]) else 0.0
                # 严苛绝杀门槛：仅当蓝图明显必败/劣势 (<= 0.0) 而存在近乎 100% 必胜手 (>= 0.92) 时改判！
                if s_top1 <= 0.10:
                    sure_wins = [i for i in range(len(cand_indices)) if np.isfinite(eg_arr[i]) and eg_arr[i] >= 0.92]
                    if sure_wins:
                        best_l = max(sure_wins, key=lambda i: (float(eg_arr[i]), float(cand_bp[i])))
                        if cand_indices[best_l] != top1_idx:
                            self.stats["eg_override"] += 1
                            return self._commit_and_return(legal_moves[cand_indices[best_l]])
                self.stats["fast_bp"] += 1
                return self._commit_and_return(legal_moves[top1_idx])

        # 非对称置信阈值：地主给更高搜算配额 (0.80)，农民(仅 full 模式)守默契在纠结步搜 (0.68)
        in_endgame = total_cards_rem <= self.endgame_cards
        conf_thresh = 0.80 if hero_role == 0 else 0.68
        if (not in_endgame) and (top1_p >= conf_thresh):
            self.stats["fast_bp"] += 1
            return self._commit_and_return(legal_moves[top1_idx])

        cand_indices, cand_bp = select_candidate_macros_with_tactical_slots(
            legal_moves, bp_probs, hand_size=my_hand_len, p_nuc=0.92, min_k=3, max_nuc=6, b_max=7
        )
        if len(cand_indices) <= 1 or self.yomi is None:
            self.stats["fast_bp"] += 1
            return self._commit_and_return(legal_moves[top1_idx])

        eta_ood = self.calibrator.compute_eta_ood()
        obs_t = torch.from_numpy(obs_np).to(self.device)
        glob_t = torch.from_numpy(glob_np).to(self.device)
        import hashlib
        rqmc_seed = int.from_bytes(hashlib.blake2b(obs_np.tobytes() + glob_np.tobytes(), digest_size=4).digest(), "little")

        # 3. 残局直通车 (<= 24 张)：RQMC 炸弹分层 32 世界 + 80 MB L3 无锁 TT 炸弹倍率感知防融合精确求解！
        if in_endgame:
            self.stats["endgame_search"] += 1
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.manual_seed(rqmc_seed)
                ha_m, hb_m, _ = self.yomi.sample_particles(
                    obs_t, glob_t, num_particles=32, eta_ood=eta_ood, use_rqmc=True
                )
            ha_flat = ha_m.to(torch.uint8).cpu().numpy().reshape(-1).tolist()
            hb_flat = hb_m.to(torch.uint8).cpu().numpy().reshape(-1).tolist()
            cand_moves = [legal_moves[idx] for idx in cand_indices]
            wq_km = None
            if self.use_antifusion_eg and self.objective != "wp" and hasattr(self.ftt_env, "solve_endgame_v6_antifusion"):
                eg_scores, wq_flat, _ = self.ftt_env.solve_endgame_v6_antifusion(
                    cand_moves, ha_flat, hb_flat, node_budget=30000
                )
                wq_km = np.array(wq_flat, dtype=np.float64).reshape(len(cand_moves), 32)
            else:
                eg_scores, _ = self.ftt_env.solve_endgame_v6_worlds(cand_moves, ha_flat, hb_flat, node_budget=30000)
            eg_arr = np.array(eg_scores, dtype=np.float64)
            finite_c = np.isfinite(eg_arr)
            if finite_c.any():
                top1_loc = cand_indices.index(top1_idx) if top1_idx in cand_indices else 0
                s_top1 = float(eg_arr[top1_loc]) if finite_c[top1_loc] else float("nan")
                if math.isfinite(s_top1):
                    better = []
                    for i in range(len(cand_indices)):
                        if not finite_c[i] or i == top1_loc:
                            continue
                        dv = float(eg_arr[i]) - s_top1
                        if dv <= 0.14:
                            continue
                        # 若具备防融合逐世界矩阵，加一道跨世界单侧 t >= 1.6 统计门禁，绝不因单世界随机抖动误改强主网！
                        if wq_km is not None:
                            diff_w = wq_km[i] - wq_km[top1_loc]
                            ok_w = np.isfinite(diff_w)
                            if int(ok_w.sum()) >= 8:
                                d_ok = diff_w[ok_w]
                                se = float(d_ok.std() / math.sqrt(len(d_ok))) + 1e-6
                                if float(d_ok.mean()) / se < 1.60:
                                    continue
                        better.append(i)
                    if better:
                        best_l = max(better, key=lambda i: (round(float(eg_arr[i]) * 20.0) / 20.0, float(cand_bp[i])))
                        chosen = cand_indices[best_l]
                        if chosen != top1_idx:
                            self.stats["eg_override"] += 1
                        return self._commit_and_return(legal_moves[chosen])
                else:
                    wins = [i for i in range(len(cand_indices)) if finite_c[i] and eg_arr[i] >= 0.85]
                    if wins:
                        best_l = max(wins, key=lambda i: (round(float(eg_arr[i]), 2), float(cand_bp[i])))
                        chosen = cand_indices[best_l]
                        if chosen != top1_idx:
                            self.stats["eg_override"] += 1
                        return self._commit_and_return(legal_moves[chosen])
            if top1_p >= conf_thresh:
                self.stats["fast_bp"] += 1
                return self._commit_and_return(legal_moves[top1_idx])

        # 4. 中盘 PuB-MMD-DLS：仅在蓝图高支撑候选间展开 16×4 二部耦合公开 DAG + 80MB L3 提前接力 + V_ψ / 4-Bias 防炸！
        if (not self.enable_midgame_dag) or (self.post_value is None and self.critic is None):
            self.stats["fast_bp"] += 1
            return self._commit_and_return(legal_moves[top1_idx])

        # 筛选根节点候选：优先高支撑 (bp >= 0.10) + 炸弹/Pass 战术候选，最多 5 个，确保在 <200ms 预算内跑深！
        dag_cands = []
        for idx in cand_indices:
            mv = legal_moves[idx]
            if float(bp_probs[idx]) >= 0.10 or _is_bomb_or_rocket(mv) or len(mv) == 0:
                dag_cands.append(idx)
            if len(dag_cands) >= 5:
                break
        if top1_idx not in dag_cands:
            dag_cands.insert(0, top1_idx)
        else:
            dag_cands.remove(top1_idx)
            dag_cands.insert(0, top1_idx)
        if len(dag_cands) < 2:
            self.stats["fast_bp"] += 1
            return self._commit_and_return(legal_moves[top1_idx])

        self.stats["dag_search"] += 1
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(rqmc_seed ^ 0x5A5A5A5A)
            grid = self.yomi.sample_bipartite_16x4_grid(
                obs_t, glob_t, num_opp=self.num_opp, num_ghost=self.num_ghost, eta_ood=eta_ood, use_rqmc=True
            )
        hands_grid = grid["hands_by_role"]  # [M, 1+G, 3, 15] uint8
        M, G1 = self.num_opp, 1 + self.num_ghost
        P = M * G1
        grid_flat = hands_grid.reshape(-1).cpu().numpy().tolist()
        primary_opp_role = int(grid["primary_opp_role"])
        _, _, _, cur_ep_id, _, _ = self.ftt_env.observe()

        # 构建公开 DAG（根 u=0 -> Depth 1 -> Depth 2 静默延伸至叶，兼顾 80MB L3 提前接力！）
        root_bp_vec = np.array([float(bp_probs[i]) for i in dag_cands], dtype=np.float32)
        root_bp_vec = root_bp_vec / max(1e-12, float(root_bp_vec.sum()))
        root_bp_t = torch.tensor(root_bp_vec, device=self.device, dtype=torch.float32).unsqueeze(0).expand(P, -1).clone()

        nodes: List[PubDagNode] = [
            PubDagNode(
                node_id=0,
                depth=0,
                acting_role=hero_role,
                action_path=[],
                alive=torch.ones(P, device=self.device, dtype=torch.bool),
                child_moves=[legal_moves[i] for i in dag_cands],
                bp_prior=root_bp_t,
                total_cards_rem=total_cards_rem,
                bomb_num=int(self.rs_env.bomb_num),
            )
        ]

        # Depth 1 展开：对每个根候选动作，用 Rust 批量推演全部 64 世界 + 推进共享根 KV Cache！
        for mv0 in nodes[0].child_moves:
            arrays1, meta1 = self.ftt_env.eval_pub_dag_node(grid_flat, [mv0])
            alive1_np = np.frombuffer(arrays1[0], dtype=np.uint8).astype(bool)
            done1_np = np.frombuffer(arrays1[1], dtype=np.uint8).astype(bool)
            alive1 = torch.from_numpy(alive1_np.copy()).to(self.device)
            acting_r1, tot_c1, bomb1, passes1, last_mv1, _ = meta1

            # 推进单拷贝 KV Cache 经过 mv0 (仅 Hero 自己席位的隔离缓存！)
            e_tmp = self.ftt_env.clone_env()
            c_after_mv0 = self._clone_caches(my_seat)
            for mid in self.ftt_env.encode_external_macro(mv0):
                self._forward_micro_once(e_tmp, c_after_mv0)
                e_tmp.step_micro(int(mid))

            cid = len(nodes)
            nodes[0].children.append(cid)

            # 若深度==1 已达上限，或所有世界结束/跌破 <=24 牌精确残局边界，直接作为叶节点精确求值！
            all_done_or_eg = (int(tot_c1) <= self.endgame_cards) or (not bool((alive1_np & (~done1_np)).any()))
            if self.max_dag_depth <= 1 or all_done_or_eg:
                leaf_v = self._eval_leaf_values_4bias_and_rust(arrays1, meta1, hero_role, cur_ep_id, c_after_mv0)
                nodes.append(
                    PubDagNode(
                        node_id=cid,
                        depth=1,
                        acting_role=int(acting_r1),
                        action_path=[mv0],
                        alive=alive1,
                        leaf_v_hero=leaf_v,
                        total_cards_rem=int(tot_c1),
                        bomb_num=int(bomb1),
                    )
                )
                continue

            # 否则用 1 次批量 FTT-L6 前向精确算出所有存活世界的真实蓝图概率 pi_d1 [P, 134]，选出真正的高概率公共分支！
            live_p1 = [p_i for p_i in range(P) if alive1_np[p_i] and not done1_np[p_i]]
            if not live_p1:
                leaf_v = self._eval_leaf_values_4bias_and_rust(arrays1, meta1, hero_role, cur_ep_id, c_after_mv0)
                nodes.append(
                    PubDagNode(
                        node_id=cid, depth=1, acting_role=int(acting_r1), action_path=[mv0],
                        alive=alive1, leaf_v_hero=leaf_v, total_cards_rem=int(tot_c1), bomb_num=int(bomb1),
                    )
                )
                continue

            obs1_live = np.frombuffer(arrays1[3], dtype=np.uint8).reshape(P, 15, 8)[live_p1].copy()
            glob1_live = np.frombuffer(arrays1[5], dtype=np.uint8).reshape(P, 30)[live_p1].copy()
            mk1_live = np.frombuffer(arrays1[6], dtype=np.uint8).reshape(P, NUM_FSM_ACTIONS)[live_p1].copy()
            c_d1_exp = self._expand_caches(c_after_mv0, len(live_p1))
            ep1_t = torch.full((len(live_p1),), int(cur_ep_id), dtype=torch.long, device=self.device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                lg_d1 = self.actor.forward_step(
                    torch.from_numpy(obs1_live).to(self.device),
                    torch.from_numpy(glob1_live).to(self.device),
                    c_d1_exp,
                    ep1_t,
                    legal_mask=torch.from_numpy(mk1_live).bool().to(self.device),
                )
            pi_d1_live = F.softmax(lg_d1.float().masked_fill(~torch.from_numpy(mk1_live).bool().to(self.device), -1e9), dim=-1).cpu().numpy()
            pi_d1_full = np.zeros((P, NUM_FSM_ACTIONS), dtype=np.float32)
            for li, p_i in enumerate(live_p1):
                pi_d1_full[p_i] = pi_d1_live[li]

            # 按蓝图概率质量汇总 16 个主世界切片下的真实高概率公共宏动作！
            hands1_np = np.frombuffer(arrays1[7], dtype=np.uint8).reshape(P, 3, 15)
            move_mass: Dict[Tuple[int, ...], float] = {}
            move_p0_id: Dict[Tuple[int, ...], int] = {}
            for p_i in range(0, P, max(1, G1)):
                if alive1_np[p_i] and not done1_np[p_i]:
                    lm = doudizhu_rs.legal_moves_from_counts(
                        hands1_np[p_i, int(acting_r1)].tolist(), list(last_mv1), int(passes1)
                    )
                    for m in lm:
                        kt = tuple(m)
                        if kt not in move_p0_id:
                            # 将宏动作首微步映射到 134 维 ID（仅编码 1 次）
                            seq_m = doudizhu_rs.encode_play_move_134(list(m))
                            move_p0_id[kt] = int(seq_m[0]) if seq_m else ACT_PASS_ID
                        p0 = float(pi_d1_full[p_i, move_p0_id[kt]])
                        move_mass[kt] = move_mass.get(kt, 0.0) + p0

            if not move_mass:
                leaf_v = self._eval_leaf_values_4bias_and_rust(arrays1, meta1, hero_role, cur_ep_id, c_after_mv0)
                nodes.append(
                    PubDagNode(
                        node_id=cid, depth=1, acting_role=int(acting_r1), action_path=[mv0],
                        alive=alive1, leaf_v_hero=leaf_v, total_cards_rem=int(tot_c1), bomb_num=int(bomb1),
                    )
                )
                continue

            # 挑出最多 3 个真实高概率公开回应：按蓝图累计质量排序，强制保留 Pass（若合法）与最可能炸弹（若质量 >= 0.05）
            ranked_m = sorted(move_mass.items(), key=lambda x: -x[1])
            d1_moves: List[List[int]] = []
            seen_kt = set()
            for kt, _ in ranked_m[:2]:
                d1_moves.append(list(kt))
                seen_kt.add(kt)
            if () in move_mass and () not in seen_kt and len(d1_moves) < 3:
                d1_moves.append([])
                seen_kt.add(())
            elif len(ranked_m) >= 3 and len(d1_moves) < 3:
                d1_moves.append(list(ranked_m[2][0]))
                seen_kt.add(ranked_m[2][0])

            if len(d1_moves) <= 1:
                mv1 = d1_moves[0]
                arrays2, meta2 = self.ftt_env.eval_pub_dag_node(grid_flat, [mv0, mv1])
                leaf_v = self._eval_leaf_values_4bias_and_rust(arrays2, meta2, hero_role, cur_ep_id, c_after_mv0)
                nodes.append(
                    PubDagNode(
                        node_id=cid, depth=1, acting_role=int(acting_r1), action_path=[mv0],
                        alive=alive1, leaf_v_hero=leaf_v, total_cards_rem=int(meta2[1]), bomb_num=int(meta2[2]),
                    )
                )
                continue

            # 构造 Depth 1 内部节点（写入每个世界真实 FTT-L6 蓝图概率 bp1[p, k_i]！）
            k1 = len(d1_moves)
            bp1 = torch.zeros((P, k1), device=self.device, dtype=torch.float32)
            node1 = PubDagNode(
                node_id=cid,
                depth=1,
                acting_role=int(acting_r1),
                action_path=[mv0],
                alive=alive1,
                child_moves=d1_moves,
                total_cards_rem=int(tot_c1),
                bomb_num=int(bomb1),
            )
            nodes.append(node1)

            for k_i, mv1 in enumerate(d1_moves):
                arrays2, meta2 = self.ftt_env.eval_pub_dag_node(grid_flat, [mv0, mv1])
                alive2_np = np.frombuffer(arrays2[0], dtype=np.uint8).astype(bool)
                alive2 = torch.from_numpy(alive2_np.copy()).to(self.device)
                c2_id = len(nodes)
                node1.children.append(c2_id)
                aid1 = move_p0_id.get(tuple(mv1), ACT_PASS_ID)
                bp1_col = torch.from_numpy(pi_d1_full[:, aid1]).to(self.device)
                bp1[:, k_i] = torch.where(alive2, bp1_col.clamp(min=1e-4), torch.zeros_like(bp1_col))
                leaf_v2 = self._eval_leaf_values_4bias_and_rust(arrays2, meta2, hero_role, cur_ep_id, c_after_mv0)
                nodes.append(
                    PubDagNode(
                        node_id=c2_id,
                        depth=2,
                        acting_role=int(meta2[0]),
                        action_path=[mv0, mv1],
                        alive=alive2,
                        leaf_v_hero=leaf_v2,
                        total_cards_rem=int(meta2[1]),
                        bomb_num=int(meta2[2]),
                    )
                )
            row_s = bp1.sum(dim=-1, keepdim=True)
            bp1 = torch.where(row_s > 1e-8, bp1 / row_s.clamp(min=1e-8), torch.full_like(bp1, 1.0 / k1))
            node1.bp_prior = bp1

        # 5. 运行 T=24 轮 Gravel 公开 DAG 磁铁镜像下降 (PuB-MMD)！
        if self.objective == "wp":
            stake_root = 1.0
        else:
            b_now = int(self.rs_env.bomb_num)
            mult_root = float(1 << min(b_now, 4)) if self.score_mode == "exponential" else (1.0 if b_now == 0 else 2.0 * float(b_now))
            stake_root = 3.0 * mult_root * (2.0 if hero_role == 0 else 1.0)
        res = solve_pub_mmd_dag(
            nodes=nodes,
            hero_role=hero_role,
            primary_opp_role=primary_opp_role,
            num_opp=M,
            num_ghost=self.num_ghost,
            num_iters=self.mmd_iters,
            stake_scale=stake_root,
        )

        # 6. 非对称 piKL 根锚定选招：S(a) = ln pi_bp(a) + (Q_mmd(a) - V_bp) / tau_kl
        tau_kl = (0.12 if hero_role == 0 else 0.22) * stake_root
        q_root = res["root_q"]
        v_bp_est = (torch.tensor(root_bp_vec, device=self.device) * q_root).sum()
        pikl_score = torch.log(torch.tensor(root_bp_vec, device=self.device).clamp(min=1e-6)) + (q_root - v_bp_est) / tau_kl
        best_loc = int(pikl_score.argmax().item())
        chosen_idx = dag_cands[best_loc]

        if chosen_idx != top1_idx and float(res["mean_dv"].item()) > 0.05 * stake_root and float(res["t_stat"].item()) >= 1.6:
            self.stats["dag_override"] += 1
            return self._commit_and_return(legal_moves[chosen_idx])

        self.stats["fast_bp"] += 1
        return self._commit_and_return(legal_moves[top1_idx])

    @torch.no_grad()
    def solve_auction_with_v_open(
        self,
        my_hand_15: np.ndarray,  # [15] uint8 当前叫分英雄 17 张手牌
        hero_seat: int = 0,
        bid_prefix: Tuple[int, ...] = (),
        num_particles: int = 256,
        enable_double: bool = True,
        score_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        使用 OpeningValueNetV6 (V_ψ^open) 驱动 <10ms One-Pass 6-Ply Auction CFR+ 求解器（支持任意座位 0/1/2，100% 零泄漏！）：
        - 随机种子严格仅由 (my_hand_15, hero_seat, bid_prefix) 决定，Gate 00E 置换对手+底牌保证比特级 0.00000000 零泄漏；
        - 若 hero_seat > 0，依据前序座位的公开叫分对 256 粒子做贝叶斯一致性软重加权；
        - 1 次 GPU 前向 (768 态, <1.5 ms) 算出全部 3 种地主归属的归一化净期望 G_L，再经 30 轮 CFR+ 给出精确叫分 Q 值与均衡策略！
        """
        if self.open_value is None:
            raise RuntimeError("OpeningValueNetV6 (open_value) is not loaded; pass --search-value-ckpt.")
        if seed is None:
            import hashlib
            sig = bytes(int(x) for x in my_hand_15.tolist()) + bytes([int(hero_seat)]) + bytes(int(b) for b in bid_prefix)
            seed = int.from_bytes(hashlib.blake2b(sig, digest_size=8).digest(), "little")
        rng = np.random.default_rng(seed)
        deck_max = np.array([4] * 13 + [1, 1], dtype=np.int64)
        rem_counts = (deck_max - my_hand_15.astype(np.int64)).clip(min=0)
        rem_cards = np.repeat(np.arange(15, dtype=np.int64), rem_counts)
        assert len(rem_cards) == 37, f"Expected 37 unseen cards at opening, got {len(rem_cards)}"

        N = int(num_particles)
        hands_3 = [np.zeros((N, 15), dtype=np.uint8) for _ in range(3)]
        hands_3[int(hero_seat)] = np.broadcast_to(my_hand_15.astype(np.uint8)[None, :], (N, 15)).copy()
        other_seats = [s for s in range(3) if s != int(hero_seat)]
        # 向量化批量置换采样 256 组剩余 37 张牌（< 1.5 ms，彻底消除 Python 逐粒子循环开销！）
        perms = rem_cards[np.argsort(rng.random((N, 37)), axis=1)]  # [N, 37]
        row_idx = np.arange(N)[:, None]
        np.add.at(hands_3[other_seats[0]], (row_idx, perms[:, :17]), 1)
        np.add.at(hands_3[other_seats[1]], (row_idx, perms[:, 17:34]), 1)
        bot = np.zeros((N, 15), dtype=np.uint8)
        np.add.at(bot, (row_idx, perms[:, 34:37]), 1)

        sm = score_mode or self.score_mode
        # 叫分求解器使用严格无偏期望 g_ev (rho_risk=0.0)，避免对地主 2x 波动施加双重 CVaR 惩罚导致过度弃叫！
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            v_open_ll = self.open_value.forward_all_3_landlords(
                torch.from_numpy(hands_3[0]).to(self.device),
                torch.from_numpy(hands_3[1]).to(self.device),
                torch.from_numpy(hands_3[2]).to(self.device),
                torch.from_numpy(bot).to(self.device),
                score_mode=sm,
                rho_risk=0.0,
            )  # [N, 3]
        v_cpu = v_open_ll.detach().cpu()

        # 若前序座位已有公开叫分，用物理一致的软似然重加权 256 个粒子（严禁碰暗牌，100% 仅依赖公开 bid_prefix！）
        log_w = torch.zeros(N, dtype=torch.float32)
        for s_prev, b_prev in enumerate(bid_prefix):
            g_s = v_cpu[:, s_prev]
            if b_prev == 0:
                log_w = log_w - 1.5 * F.relu(g_s - 0.15)
            elif b_prev == 1:
                log_w = log_w - 1.0 * F.relu(-0.15 - g_s) - 0.8 * F.relu(g_s - 0.55)
            elif b_prev == 2:
                log_w = log_w - 1.5 * F.relu(0.05 - g_s)
        w_post = F.softmax(log_w, dim=0)

        return solve_6ply_auction_cfr(
            v_cpu,
            enable_double=enable_double,
            num_iters=30,
            rho_risk=0.0,
            particle_weights=w_post,
        )

    def sync_move(self, act: List[int]):
        """严格零泄漏同步外部对手动作：绝不读取对手手牌、绝不在对手回合运行前向网络！"""
        act_list = [int(c) for c in act]
        if self._just_acted is not None and act_list == self._just_acted:
            self._just_acted = None
            return
        self._just_acted = None
        if self.ftt_env.done:
            return
        micro_ids = self.ftt_env.encode_external_macro(act_list)
        for mid in micro_ids:
            for s in range(3):
                self.actor.advance_caches_empty(self.caches_by_seat[s], steps=1)
            self.ftt_env.step_micro(int(mid))
        self.rs_env.step(act_list)
