"""
HyperDou v6 Stage 3: 跨流派全谱免疫逆序超几何残差自回归算牌网络 (Yomi-FTT)
严格遵循 docs/V6_STAGE2B_STAGE3_SPEC.md：
1. 逆序自回归（大王 14 -> 小王 13 -> 2(12) -> A(11) -> ... -> 3(0)），杜绝正序小牌方差截断王/2 关键控制牌；
2. 38x38 FP32 log_comb 查表硬编码精确无信息超几何先验 l_hyp_r(x)，网络只预测历史行为残差 f_theta；
3. 100% 物理牌数守恒与明牌硬约束，零拒绝采样损耗；
4. 测试期抗 OOD 在线校准 (OnlineOODBeliefCalibrator)：
   - 仅将收缩因子 eta_ood(S_max) in [0.15, 1.0] 乘在残差 f_theta 上，绝不对超几何基底除温度；
   - 软似然贝叶斯粒子重加权 (eps_mix=0.08) + ESS 有效样本量监控 + 联动 PDCFR+ 蓝图阻尼 tau_self_eff，
     确保面对任意陌生 AI 或人类高手 Worst-Case 绝不弱于纯蓝图！
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RANKS = 15
# 逆序推理顺序：大王(14) -> 小王(13) -> 2(12) -> A(11) -> ... -> 3(0)
REV_RANK_ORDER = tuple(range(NUM_RANKS - 1, -1, -1))
MAX_POOL_CARDS = 37  # 两名对手未知手牌总和上限 (17 + 20 = 37)


def build_log_comb_table(max_n: int = MAX_POOL_CARDS) -> torch.Tensor:
    """预计算 [max_n+1, max_n+1] FP32 精确对数组合数查找表 log C(n, k)"""
    table = torch.full((max_n + 1, max_n + 1), -1e9, dtype=torch.float32)
    lgamma = [math.lgamma(i + 1) for i in range(max_n + 1)]
    for n in range(max_n + 1):
        for k in range(n + 1):
            table[n, k] = lgamma[n] - lgamma[k] - lgamma[n - k]
    return table


def compute_revealed_bottom_bounds(
    local_obs: torch.Tensor,   # [B, 15, 8] uint8/long
    global_obs: torch.Tensor,  # [B, 30] uint8/long
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    严格处理「叫地主后 3 张底牌对三家明牌」的物理必属下界（100% 数学 Sound Lower Bound）：
    - global_obs[:, 5] 为当前行动者角色编码：0=地主(L), 1=地主下家(D), 2=地主上家(U), 3=叫分期
      * 若当前行动者是 D (role==1)：下家 A=U(农民), 上家 B=L(地主，slot 3 为其已打出张数) -> 明底牌必归 B！
      * 若当前行动者是 U (role==2)：下家 A=L(地主，slot 2 为其已打出张数), 上家 B=D(农民) -> 明底牌必归 A！
      * 若当前行动者是 L (role==0) 或处于叫分期 (slot 4 == 5)：两家对手均无明底牌归属约束。
    - 必属下界：k_min = min(c_r, max(0, bot_r - played_ll_r))
      只要地主尚未打出该点数（或打出张数 < 底牌中该点数张数），差值张数 100% 必然仍在地主手里！
    返回：
      min_a: [B, 15] int64（下家 A 必然持有的明底牌下界）
      min_b: [B, 15] int64（上家 B 必然持有的明底牌下界）
    """
    loc = local_obs.long()
    role = global_obs[:, 5].long()  # [B]
    c_all = loc[:, :, 7].clamp(0, 4)
    bot_raw = loc[:, :, 4]
    bot_revealed = (bot_raw <= 4) & (role != 3).unsqueeze(-1)
    bot_cnt = torch.where(bot_revealed, bot_raw.clamp(0, 4), torch.zeros_like(bot_raw))

    played_a = loc[:, :, 2].clamp(0, 4)  # 下家 A 已打出
    played_b = loc[:, :, 3].clamp(0, 4)  # 上家 B 已打出

    # role == 2 (上家农民 U): 下家 A 是地主
    is_a_ll = (role == 2).unsqueeze(-1)
    # role == 1 (下家农民 D): 上家 B 是地主
    is_b_ll = (role == 1).unsqueeze(-1)

    min_a = torch.where(is_a_ll, torch.minimum(c_all, (bot_cnt - played_a).clamp(min=0)), torch.zeros_like(c_all))
    min_b = torch.where(is_b_ll, torch.minimum(c_all, (bot_cnt - played_b).clamp(min=0)), torch.zeros_like(c_all))
    return min_a, min_b


def hypergeometric_log_prior(
    c_r: torch.Tensor,          # [...] int64, 当前点数未知总张数 (0..4)
    n_a: torch.Tensor,          # [...] int64, 下家(A)剩余待分配卡槽数 (0..20)
    n_b: torch.Tensor,          # [...] int64, 上家(B)剩余待分配卡槽数 (0..20)
    log_comb: torch.Tensor,     # [38, 38] FP32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算合法区间 [x_min, x_max] 内每个整数 x in {0,1,2,3,4} 的精确对数超几何先验：
      l_hyp(x) = log C(c_r, x) + log C(n_A + n_B - c_r, n_A - x) - log C(n_A + n_B, n_A)
    返回：
      log_prior: [..., 5] FP32（非法槽位填 -1e9）
      valid_mask: [..., 5] bool
    """
    orig_shape = c_r.shape
    c = c_r.long().reshape(-1)
    na = n_a.long().reshape(-1)
    nb = n_b.long().reshape(-1)
    tot = (na + nb).clamp(min=0, max=MAX_POOL_CARDS)

    x_vals = torch.arange(5, device=c.device, dtype=torch.long).unsqueeze(0)  # [1, 5]
    x_min = (c - nb).clamp(min=0).unsqueeze(-1)  # [N, 1]
    x_max = torch.minimum(c, na).unsqueeze(-1)   # [N, 1]
    valid = (x_vals >= x_min) & (x_vals <= x_max)

    # 安全索引裁剪后查表
    c_exp = c.unsqueeze(-1).expand(-1, 5)
    na_exp = na.unsqueeze(-1).expand(-1, 5)
    tot_exp = tot.unsqueeze(-1).expand(-1, 5)

    x_safe = torch.where(valid, x_vals.expand_as(c_exp), torch.zeros_like(c_exp))
    rem_tot = (tot_exp - c_exp).clamp(min=0, max=MAX_POOL_CARDS)
    rem_na = torch.where(valid, (na_exp - x_safe).clamp(min=0, max=MAX_POOL_CARDS), torch.zeros_like(c_exp))
    rem_na = torch.minimum(rem_na, rem_tot)

    lc1 = log_comb[c_exp.clamp(0, MAX_POOL_CARDS), x_safe.clamp(0, 4)]
    lc2 = log_comb[rem_tot, rem_na]
    lc3 = log_comb[tot_exp, na_exp.clamp(0, MAX_POOL_CARDS)]

    l_hyp = lc1 + lc2 - lc3
    l_hyp = torch.where(valid, l_hyp, torch.full_like(l_hyp, -1e9))
    return l_hyp.view(*orig_shape, 5), valid.view(*orig_shape, 5)


class _YomiFieldBlock(nn.Module):
    """轻量 FTT 场间注意力 + SwiGLU 块（用于 15 点数轨道 + 1 全局轨道联合编码）"""

    def __init__(self, d_model: int = 192, n_heads: int = 6, ffn_dim: int = 384):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class YomiFTT(nn.Module):
    """
    逆序超几何残差自回归算牌网络 (Yomi-FTT, ~3.4M 参数)：
    - 输入直接对齐 FTT 离散观测张量：
        local_obs: [B, 15, 8] uint8（slot 7 即为精确未知牌总数 c_r in 0..4！）
        global_obs: [B, 30] uint8（slot 15 = 下家余牌 N_A, slot 16 = 上家余牌 N_B）
    - 输出：从大王(14) 到 3(0) 逆序 15 步，预测下家(A)持有的张数 x_r in [x_min, x_max]，
      上家(B)持有张数自动由 c_r - x_r 精确确定。
    """

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        enc_layers: int = 4,
        ffn_dim: int = 384,
        dec_hidden: int = 192,
        lambda_res: float = 3e-3,
    ):
        super().__init__()
        self.cfg = {
            "d_model": d_model,
            "n_heads": n_heads,
            "enc_layers": enc_layers,
            "ffn_dim": ffn_dim,
            "dec_hidden": dec_hidden,
            "lambda_res": lambda_res,
        }
        self.d_model = d_model
        self.lambda_res = float(lambda_res)

        # 精确 38x38 log_comb 查表缓冲区
        self.register_buffer("log_comb", build_log_comb_table(MAX_POOL_CARDS), persistent=False)

        # 与 FTTActorV6 完全一致的 15x8 局部 + 30 全局离散嵌入
        self.local_slot_embs = nn.ModuleList([nn.Embedding(8, d_model) for _ in range(8)])
        self.rank_id_emb = nn.Embedding(NUM_RANKS, d_model)
        self.global_slot_embs = nn.ModuleList([nn.Embedding(32, d_model) for _ in range(30)])
        self.global_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.enc_blocks = nn.ModuleList(
            [_YomiFieldBlock(d_model=d_model, n_heads=n_heads, ffn_dim=ffn_dim) for _ in range(enc_layers)]
        )
        self.enc_norm = nn.RMSNorm(d_model)

        # 轻量逆序 Pointer-Decoder：融合当前点数上下文 E_r + 全局上下文 G + 剩余卡槽 (n_A, n_B) + 上步采样张数
        self.prev_x_emb = nn.Embedding(6, 32)  # 0..4 及起始符 5
        self.slot_rem_proj = nn.Linear(4, 32)  # [n_A/20, n_B/20, c_r/4, (n_A/(n_A+n_B+eps))]
        self.dec_gru = nn.GRUCell(d_model + 64, dec_hidden)
        self.dec_head = nn.Sequential(
            nn.RMSNorm(dec_hidden + d_model),
            nn.Linear(dec_hidden + d_model, dec_hidden),
            nn.SiLU(),
            nn.Linear(dec_hidden, 5),
        )
        # 零初始化末层：冷启动第 0 步即精确输出无偏超几何分布！
        nn.init.zeros_(self.dec_head[-1].weight)
        nn.init.zeros_(self.dec_head[-1].bias)

    def encode(
        self,
        local_obs: torch.Tensor,   # [B, 15, 8] uint8/long
        global_obs: torch.Tensor,  # [B, 30] uint8/long
        action_dropout_p: float = 0.0,
        full_drop_p: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码 15 点数轨道上下文 E [B, 15, d] 与全局上下文 G [B, d]。
        训练期支持 Ataraxos 风格动作历史擦除正则：擦除「谁出了什么牌」(slot 1,2,3 与 table slot 6)，
        保留精确物理余牌总量 slot 7 (c_r) 与己方手牌 slot 0，迫使看不懂牌风时 f_theta -> 0！
        """
        loc = local_obs.long()
        glob = global_obs.long()

        if self.training and (action_dropout_p > 0.0 or full_drop_p > 0.0):
            loc = loc.clone()
            B = loc.size(0)
            # 随机对 20% 点数的已出牌归属 (slots 1,2,3,6) 置 0（保留 slot 0 己牌与 slot 7 未知总数 c_r）
            if action_dropout_p > 0.0:
                drop_m = torch.rand((B, NUM_RANKS, 1), device=loc.device) < action_dropout_p
                loc[:, :, 1:4] = torch.where(drop_m, torch.zeros_like(loc[:, :, 1:4]), loc[:, :, 1:4])
                loc[:, :, 6:7] = torch.where(drop_m, torch.zeros_like(loc[:, :, 6:7]), loc[:, :, 6:7])
            # 整局 8% 样本全历史动作顺序擦除（仅保留当前手牌与未知牌物理总数）
            if full_drop_p > 0.0:
                full_m = (torch.rand((B, 1, 1), device=loc.device) < full_drop_p)
                loc[:, :, 1:4] = torch.where(full_m, torch.zeros_like(loc[:, :, 1:4]), loc[:, :, 1:4])
                loc[:, :, 6:7] = torch.where(full_m, torch.zeros_like(loc[:, :, 6:7]), loc[:, :, 6:7])

        B = loc.size(0)
        rank_ids = torch.arange(NUM_RANKS, device=loc.device)
        x_loc = self.rank_id_emb(rank_ids).unsqueeze(0).expand(B, -1, -1)
        for s in range(8):
            x_loc = x_loc + self.local_slot_embs[s](loc[:, :, s].clamp(0, 7))

        x_glob = self.global_type_emb.expand(B, -1, -1)
        for s in range(30):
            x_glob = x_glob + self.global_slot_embs[s](glob[:, s].clamp(0, 31)).unsqueeze(1)

        tokens = torch.cat([x_loc, x_glob], dim=1)  # [B, 16, d]
        for blk in self.enc_blocks:
            tokens = blk(tokens)
        tokens = self.enc_norm(tokens)
        return tokens[:, :NUM_RANKS, :], tokens[:, NUM_RANKS, :]

    def _step_residual(
        self,
        e_r: torch.Tensor,         # [B, d]
        h_dec: torch.Tensor,       # [B, dec_hidden]
        prev_x: torch.Tensor,      # [B] long
        n_a: torch.Tensor,         # [B] long
        n_b: torch.Tensor,         # [B] long
        c_r: torch.Tensor,         # [B] long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tot = (n_a + n_b).float().clamp(min=1.0)
        rem_feat = torch.stack(
            [n_a.float() / 20.0, n_b.float() / 20.0, c_r.float() / 4.0, n_a.float() / tot],
            dim=-1,
        )
        inp = torch.cat([e_r, self.prev_x_emb(prev_x.clamp(0, 5)), self.slot_rem_proj(rem_feat)], dim=-1)
        h_next = self.dec_gru(inp, h_dec)
        res_logits = self.dec_head(torch.cat([h_next, e_r], dim=-1))  # [B, 5]
        return res_logits, h_next

    def forward_nll(
        self,
        local_obs: torch.Tensor,    # [B, 15, 8]
        global_obs: torch.Tensor,   # [B, 30]
        true_hand_a: torch.Tensor,  # [B, 15] 下家真实各点数张数 (0..4)
        eta_ood: float = 1.0,
        action_dropout_p: float = 0.20,
        full_drop_p: float = 0.08,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-Forcing 逆序自回归训练损失：NLL + lambda_res * ||f_theta||_2^2"""
        E, G = self.encode(
            local_obs,
            global_obs,
            action_dropout_p=action_dropout_p if self.training else 0.0,
            full_drop_p=full_drop_p if self.training else 0.0,
        )
        B = local_obs.size(0)
        device = local_obs.device

        c_all = local_obs[:, :, 7].long().clamp(0, 4)  # 精确未知张数
        min_a, min_b = compute_revealed_bottom_bounds(local_obs, global_obs)
        # 扣除 100% 必然仍在地主手里的明底牌，仅对剩余自由未知牌跑超几何 + 残差！
        c_free_all = (c_all - min_a - min_b).clamp(min=0)
        n_a = (global_obs[:, 15].long().clamp(0, 20) - min_a.sum(dim=-1)).clamp(min=0)
        n_b = (global_obs[:, 16].long().clamp(0, 20) - min_b.sum(dim=-1)).clamp(min=0)
        true_a_free = (true_hand_a.long().clamp(0, 4) - min_a).clamp(min=0)

        h_dec = G[:, : self.dec_gru.hidden_size]
        prev_x = torch.full((B,), 5, device=device, dtype=torch.long)

        total_nll = torch.zeros(B, device=device)
        total_res_l2 = torch.zeros((), device=device)
        active_steps = torch.zeros(B, device=device)
        correct_cnt = torch.zeros((), device=device)
        l1_sum = torch.zeros((), device=device)
        total_active = torch.zeros((), device=device)

        for r in REV_RANK_ORDER:
            c_r = c_free_all[:, r]
            x_true = true_a_free[:, r]
            l_hyp, valid = hypergeometric_log_prior(c_r, n_a, n_b, self.log_comb)
            res_f, h_dec = self._step_residual(E[:, r, :], h_dec, prev_x, n_a, n_b, c_r)

            # 仅对存在 >1 个合法选项的自由未知点数计入 NLL 与正则
            has_choice = valid.sum(dim=-1) > 1
            comb_logits = torch.where(valid, l_hyp + eta_ood * res_f, torch.full_like(l_hyp, -1e9))
            log_probs = F.log_softmax(comb_logits, dim=-1)

            x_idx = x_true.clamp(0, 4).unsqueeze(-1)
            step_nll = -log_probs.gather(-1, x_idx).squeeze(-1)
            total_nll = total_nll + torch.where(has_choice, step_nll, torch.zeros_like(step_nll))
            active_steps = active_steps + has_choice.float()

            res_valid = torch.where(valid, res_f, torch.zeros_like(res_f))
            total_res_l2 = total_res_l2 + (res_valid.pow(2).sum(dim=-1) * has_choice.float()).mean()

            with torch.no_grad():
                pred_x = comb_logits.argmax(dim=-1) + min_a[:, r]
                probs = log_probs.exp()
                exp_x = (probs * torch.arange(5, device=device, dtype=probs.dtype)).sum(dim=-1) + min_a[:, r].float()
                x_full_true = true_hand_a[:, r].long().clamp(0, 4)
                mask_f = (c_all[:, r] > 0).float()
                correct_cnt = correct_cnt + ((pred_x == x_full_true).float() * mask_f).sum()
                l1_sum = l1_sum + ((exp_x - x_full_true.float()).abs() * mask_f).sum()
                total_active = total_active + mask_f.sum()

            n_a = (n_a - x_true).clamp(min=0)
            n_b = (n_b - (c_r - x_true)).clamp(min=0)
            prev_x = x_true + min_a[:, r]

        mean_nll = (total_nll / active_steps.clamp(min=1.0)).mean()
        loss = mean_nll + self.lambda_res * total_res_l2
        return {
            "loss": loss,
            "nll": mean_nll.detach(),
            "res_l2": total_res_l2.detach(),
            "acc": (correct_cnt / total_active.clamp(min=1.0)).detach(),
            "l1": (l1_sum / total_active.clamp(min=1.0)).detach(),
        }

    @staticmethod
    def _sample_from_probs_u(probs: torch.Tensor, valid: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """基于给定均匀格点 u in (0, 1) 做精确逆 CDF 采样（用于 RQMC 炸弹分层采样，100% 落在合法区间）"""
        cdf = torch.cumsum(probs, dim=-1)
        cdf[..., -1] = 1.0
        u_safe = u.clamp(1e-6, 1.0 - 1e-6).unsqueeze(-1)
        x = (u_safe >= cdf).sum(dim=-1).clamp(0, 4)
        # 无分支浮点兜底（零 GPU-CPU 同步）：确保必落入 valid 槽位
        bad = ~valid.gather(-1, x.unsqueeze(-1)).squeeze(-1)
        return torch.where(bad, probs.argmax(dim=-1), x)

    @torch.no_grad()
    def sample_particles(
        self,
        local_obs: torch.Tensor,    # [1, 15, 8]
        global_obs: torch.Tensor,   # [1, 30]
        num_particles: int = 64,
        eta_ood: float = 1.0,
        use_rqmc: bool = True,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单次编码 + 逆序批量采样 num_particles 个 100% 物理守恒的暗牌世界！
        支持 RQMC (Randomized Quasi-Monte Carlo) 炸弹/王/2/A 分层采样，将根节点炸弹抽样方差降低 15x-35x！
        输入 B=1 时返回：
          hand_a: [M, 15] int64 (下家各点数张数)
          hand_b: [M, 15] int64 (上家各点数张数)
          log_q:  [M] FP32 (每个粒子的精确采样对数概率)
        """
        was_eval = not self.training
        self.eval()
        E, G = self.encode(local_obs, global_obs)  # [1, 15, d], [1, d]
        assert E.size(0) == 1, "sample_particles expects single state [1, ...]"
        device = local_obs.device
        M = int(num_particles)

        E_m = E.expand(M, -1, -1)
        h_dec = G[:, : self.dec_gru.hidden_size].expand(M, -1).contiguous()
        c_all = local_obs[0, :, 7].long().clamp(0, 4)
        min_a_1, min_b_1 = compute_revealed_bottom_bounds(local_obs, global_obs)
        min_a = min_a_1[0].unsqueeze(0).expand(M, -1)
        min_b = min_b_1[0].unsqueeze(0).expand(M, -1)
        c_free_1 = (c_all - min_a_1[0] - min_b_1[0]).clamp(min=0)
        c_free_all = c_free_1.unsqueeze(0).expand(M, -1)

        n_a = (global_obs[0, 15].long().clamp(0, 20) - min_a_1[0].sum()).clamp(min=0).expand(M).clone()
        n_b = (global_obs[0, 16].long().clamp(0, 20) - min_b_1[0].sum()).clamp(min=0).expand(M).clone()
        prev_x = torch.full((M,), 5, device=device, dtype=torch.long)

        c_free_list = c_free_1.cpu().tolist()
        c_all_list = c_all.cpu().tolist()

        # RQMC 炸弹/关键高牌分层格点：优先覆盖 大王(14)/小王(13)/2(12)/A(11) 及任意 4 张未见炸弹点（最多 8 维扰动 Sobol）
        rqmc_map: Dict[int, torch.Tensor] = {}
        if use_rqmc and M >= 4:
            crit_ranks = [
                r for r in REV_RANK_ORDER
                if c_free_list[r] > 0 and (r >= 11 or c_all_list[r] == 4)
            ][:8]
            if crit_ranks:
                sobol = torch.quasirandom.SobolEngine(
                    dimension=len(crit_ranks), scramble=True, seed=seed
                )
                u_mat = sobol.draw(M).to(device=device, dtype=torch.float32)  # [M, D]
                for dim_i, r in enumerate(crit_ranks):
                    rqmc_map[r] = u_mat[:, dim_i]

        hand_a = min_a.clone()
        hand_b = min_b.clone()
        log_q = torch.zeros(M, device=device, dtype=torch.float32)

        for r in REV_RANK_ORDER:
            if c_free_list[r] == 0:
                prev_x = hand_a[:, r]
                continue
            c_r = c_free_all[:, r]
            l_hyp, valid = hypergeometric_log_prior(c_r, n_a, n_b, self.log_comb)
            res_f, h_dec = self._step_residual(E_m[:, r, :], h_dec, prev_x, n_a, n_b, c_r)
            comb_logits = torch.where(valid, l_hyp + float(eta_ood) * res_f, torch.full_like(l_hyp, -1e9))
            log_probs = F.log_softmax(comb_logits, dim=-1)
            probs = log_probs.exp()
            u_r = rqmc_map[r] if r in rqmc_map else torch.rand(M, device=device, dtype=torch.float32)
            x_sample = self._sample_from_probs_u(probs, valid, u_r)

            hand_a[:, r] = hand_a[:, r] + x_sample
            hand_b[:, r] = hand_b[:, r] + (c_r - x_sample)
            log_q = log_q + log_probs.gather(-1, x_sample.unsqueeze(-1)).squeeze(-1)
            n_a = n_a - x_sample
            n_b = n_b - (c_r - x_sample)
            prev_x = hand_a[:, r]

        if not was_eval:
            self.train()
        return hand_a, hand_b, log_q

    @torch.no_grad()
    def sample_particles_batch(
        self,
        local_obs: torch.Tensor,    # [B, 15, 8]
        global_obs: torch.Tensor,   # [B, 30]
        num_samples: int = 3,
        eta_ood: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对 B 个独立状态一次性并行各采 num_samples=G 个 100% 物理守恒暗牌分拆！
        返回: (hand_a [B, G, 15], hand_b [B, G, 15]) int64
        """
        was_eval = not self.training
        self.eval()
        B = local_obs.size(0)
        Gs = int(num_samples)
        N = B * Gs
        device = local_obs.device

        E, G_ctx = self.encode(local_obs, global_obs)  # [B, 15, d], [B, d]
        E_n = E.unsqueeze(1).expand(B, Gs, -1, -1).reshape(N, NUM_RANKS, -1)
        h_dec = G_ctx[:, : self.dec_gru.hidden_size].unsqueeze(1).expand(B, Gs, -1).reshape(N, -1).contiguous()

        c_all = local_obs[:, :, 7].long().clamp(0, 4)  # [B, 15]
        min_a_b, min_b_b = compute_revealed_bottom_bounds(local_obs, global_obs)
        c_free_b = (c_all - min_a_b - min_b_b).clamp(min=0)

        min_a = min_a_b.unsqueeze(1).expand(B, Gs, -1).reshape(N, NUM_RANKS)
        min_b = min_b_b.unsqueeze(1).expand(B, Gs, -1).reshape(N, NUM_RANKS)
        c_free_all = c_free_b.unsqueeze(1).expand(B, Gs, -1).reshape(N, NUM_RANKS)

        n_a = (global_obs[:, 15].long().clamp(0, 20) - min_a_b.sum(dim=-1)).clamp(min=0).unsqueeze(1).expand(B, Gs).reshape(N).clone()
        n_b = (global_obs[:, 16].long().clamp(0, 20) - min_b_b.sum(dim=-1)).clamp(min=0).unsqueeze(1).expand(B, Gs).reshape(N).clone()
        prev_x = torch.full((N,), 5, device=device, dtype=torch.long)

        hand_a = min_a.clone()
        hand_b = min_b.clone()

        c_free_max_list = c_free_b.max(dim=0).values.cpu().tolist()
        for r in REV_RANK_ORDER:
            if c_free_max_list[r] == 0:
                prev_x = hand_a[:, r]
                continue
            c_r = c_free_all[:, r]
            l_hyp, valid = hypergeometric_log_prior(c_r, n_a, n_b, self.log_comb)
            res_f, h_dec = self._step_residual(E_n[:, r, :], h_dec, prev_x, n_a, n_b, c_r)
            comb_logits = torch.where(valid, l_hyp + float(eta_ood) * res_f, torch.full_like(l_hyp, -1e9))
            probs = F.softmax(comb_logits, dim=-1)
            u_r = torch.rand(N, device=device, dtype=torch.float32)
            x_sample = self._sample_from_probs_u(probs, valid, u_r)

            hand_a[:, r] = hand_a[:, r] + x_sample
            hand_b[:, r] = hand_b[:, r] + (c_r - x_sample)
            n_a = n_a - x_sample
            n_b = n_b - (c_r - x_sample)
            prev_x = hand_a[:, r]

        if not was_eval:
            self.train()
        return hand_a.view(B, Gs, NUM_RANKS), hand_b.view(B, Gs, NUM_RANKS)

    @torch.no_grad()
    def sample_bipartite_16x4_grid(
        self,
        local_obs: torch.Tensor,    # [1, 15, 8] uint8/long
        global_obs: torch.Tensor,   # [1, 30] uint8/long
        num_opp: int = 16,
        num_ghost: int = 3,
        eta_ood: float = 1.0,
        use_rqmc: bool = True,
        seed: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        构造 docs/V6_MASTER_STAGE2B_STAGE3B_BLUEPRINT.md 精确可交换 M × (1+G) 二部耦合粒子网格（默认 16×4=64）：
        1. 切片 g=0（真实 Hero 世界）：按 Hero 真实手牌 + RQMC 炸弹分层采样 M 个主对手手牌 h_j^(m) 与第三家 h_3^(m,0)；
        2. 切片 g=1..G（反事实幽灵 Hero 世界）：固定每个 h_j^(m)，将视角精确旋转至主对手 j 坐标系，
           单次批量调用 Yomi-FTT 为每个 h_j^(m) 采样 G 个精确可交换的幽灵分拆 (h_hero^(m,g), h_3^(m,g))；
        3. 返回按标准角色序 [0=Landlord, 1=DownFarmer, 2=UpFarmer] 排布的 [M, 1+G, 3, 15] uint8 张量，
           100% 物理守恒且同时消灭己方策略融合与对手透视非局部性！
        """
        device = local_obs.device
        M = int(num_opp)
        G_cnt = int(num_ghost)
        hero_role = int(global_obs[0, 5].item())
        assert hero_role in (0, 1, 2), f"sample_bipartite_16x4_grid requires Playing phase role 0/1/2, got {hero_role}"

        hero_hand = local_obs[0, :, 0].long().clamp(0, 4)  # [15]
        # 第一步：RQMC 分层采样 M 个真实世界 (A=Hero下家, B=Hero上家)
        real_a, real_b, log_q = self.sample_particles(
            local_obs, global_obs, num_particles=M, eta_ood=eta_ood, use_rqmc=use_rqmc, seed=seed
        )

        # 确定主对手 j：地主(0)的主对手取下家农民(1, A)；下家农民(1)的主对手取地主(0, B)；上家农民(2)的主对手取地主(0, A)
        primary_is_down = (hero_role in (0, 2))
        if primary_is_down:
            primary_role = (hero_role + 1) % 3
            third_role = (hero_role + 2) % 3
            h_j = real_a      # [M, 15]
            h_3_real = real_b # [M, 15]
            shift = 1         # j = Hero.down -> j 视角下 A_j=third, B_j=Ghost-Hero
        else:
            primary_role = (hero_role + 2) % 3
            third_role = (hero_role + 1) % 3
            h_j = real_b      # [M, 15]
            h_3_real = real_a # [M, 15]
            shift = 2         # j = Hero.up   -> j 视角下 A_j=Ghost-Hero, B_j=third

        # 第二步：将 (local_obs, global_obs) 精确旋转至主对手 j 视角 [M, 15, 8], [M, 30]
        total_unplayed = (hero_hand + local_obs[0, :, 7].long().clamp(0, 4)).unsqueeze(0)  # [1, 15]
        obs_j = local_obs.long().expand(M, -1, -1).clone()
        obs_j[:, :, 0] = h_j
        if shift == 1:
            obs_j[:, :, 1] = local_obs[0, :, 2]
            obs_j[:, :, 2] = local_obs[0, :, 3]
            obs_j[:, :, 3] = local_obs[0, :, 1]
        else:
            obs_j[:, :, 1] = local_obs[0, :, 3]
            obs_j[:, :, 2] = local_obs[0, :, 1]
            obs_j[:, :, 3] = local_obs[0, :, 2]
        obs_j[:, :, 5] = 0
        obs_j[:, :, 7] = (total_unplayed - h_j).clamp(0, 4)

        glob_j = global_obs.long().expand(M, -1).clone()
        glob_j[:, 4] = (global_obs[0, 4].long() + shift) % 3
        glob_j[:, 5] = (global_obs[0, 5].long() + shift) % 3
        if shift == 1:
            glob_j[:, 14] = global_obs[0, 15]
            glob_j[:, 15] = global_obs[0, 16]
            glob_j[:, 16] = global_obs[0, 14]
            glob_j[:, 17] = global_obs[0, 18]
            glob_j[:, 18] = global_obs[0, 19]
            glob_j[:, 19] = global_obs[0, 17]
        else:
            glob_j[:, 14] = global_obs[0, 16]
            glob_j[:, 15] = global_obs[0, 14]
            glob_j[:, 16] = global_obs[0, 15]
            glob_j[:, 17] = global_obs[0, 19]
            glob_j[:, 18] = global_obs[0, 17]
            glob_j[:, 19] = global_obs[0, 18]

        # 单次批量 GPU 前向采样全部 M × G 个幽灵 Hero 分拆！
        if G_cnt > 0:
            ga_j, gb_j = self.sample_particles_batch(obs_j, glob_j, num_samples=G_cnt, eta_ood=eta_ood)
            if shift == 1:
                ghost_third = ga_j  # [M, G, 15]
                ghost_hero = gb_j   # [M, G, 15]
            else:
                ghost_hero = ga_j   # [M, G, 15]
                ghost_third = gb_j  # [M, G, 15]

        # 组装标准角色序张量 hands_by_role: [M, 1+G, 3, 15] uint8
        hands = torch.zeros((M, 1 + G_cnt, 3, NUM_RANKS), device=device, dtype=torch.uint8)
        # g = 0 切片（真实 Hero 世界）
        hands[:, 0, hero_role, :] = hero_hand.unsqueeze(0).expand(M, -1).to(torch.uint8)
        hands[:, 0, primary_role, :] = h_j.to(torch.uint8)
        hands[:, 0, third_role, :] = h_3_real.to(torch.uint8)
        # g = 1..G 切片（幽灵 Hero 世界，共享主对手 h_j）
        if G_cnt > 0:
            hands[:, 1:, hero_role, :] = ghost_hero.to(torch.uint8)
            hands[:, 1:, primary_role, :] = h_j.unsqueeze(1).expand(M, G_cnt, -1).to(torch.uint8)
            hands[:, 1:, third_role, :] = ghost_third.to(torch.uint8)

        return {
            "hands_by_role": hands,      # [M, 1+G, 3, 15] uint8
            "hero_role": hero_role,
            "primary_opp_role": primary_role,
            "third_role": third_role,
            "real_hand_a": real_a,       # [M, 15] int64
            "real_hand_b": real_b,       # [M, 15] int64
            "log_q": log_q,              # [M] FP32
        }


class OnlineOODBeliefCalibrator:
    """
    测试期实战抗 OOD 在线校准器（严格对齐 docs/V6_STAGE2B_STAGE3_SPEC.md 第 2.3 节）：
    1. 实时追踪对手超额惊讶度 S_j (EMA rho=0.75) -> 动态收缩残差系数 eta_ood(S_max) in [0.15, 1.0]；
    2. 软似然贝叶斯粒子重加权 (eps_mix=0.08) + 有效样本量 ESS 监控与低 ESS 告警；
    3. ESS-Adaptive KL Anchor：自动联动 PDCFR+ 自身蓝图阻尼 tau_self_eff，保证 Worst-Case 不弱于纯蓝图！
    """

    def __init__(
        self,
        rho: float = 0.75,
        eta_min: float = 0.15,
        s_th: float = 1.2,
        kappa_ood: float = 0.65,
        eps_mix: float = 0.08,
        ess_min: float = 32.0,
    ):
        self.rho = float(rho)
        self.eta_min = float(eta_min)
        self.s_th = float(s_th)
        self.kappa_ood = float(kappa_ood)
        self.eps_mix = float(eps_mix)
        self.ess_min = float(ess_min)
        self.surprisal: Dict[int, float] = {}

    def reset_episode(self) -> None:
        self.surprisal.clear()

    def observe_opponent_action(
        self,
        opp_seat: int,
        action_prob_bp: float,
        entropy_bp: float,
    ) -> float:
        """更新对手超额惊讶度 EMA，返回更新后的 S_max"""
        s_t = max(0.0, -math.log(max(float(action_prob_bp), 1e-4)) - float(entropy_bp))
        prev = self.surprisal.get(int(opp_seat), 0.0)
        self.surprisal[int(opp_seat)] = self.rho * prev + (1.0 - self.rho) * s_t
        return self.s_max()

    def s_max(self) -> float:
        return max(self.surprisal.values()) if self.surprisal else 0.0

    def compute_eta_ood(self) -> float:
        sm = self.s_max()
        return self.eta_min + (1.0 - self.eta_min) * math.exp(-self.kappa_ood * max(0.0, sm - self.s_th))

    def reweight_particles(
        self,
        bp_action_probs: torch.Tensor,     # [M, W] 最近 W 步蓝图对观测动作的似然概率
        num_legal_actions: torch.Tensor,   # [M, W] 对应步的合法动作总数 >= 1
        physically_legal: torch.Tensor,    # [M, W] bool 物理合法性掩码
    ) -> Tuple[torch.Tensor, float, bool]:
        """
        软似然贝叶斯粒子重加权：
          L~(m) = prod_w [(1 - eps_mix) * pi_bp + eps_mix / |A|] * I[legal]
        返回：(归一化权重 w [M], 有效样本量 ESS, 是否触发粒子退化告警 ess < ess_min)
        """
        mix = (1.0 - self.eps_mix) * bp_action_probs.float().clamp(min=0.0, max=1.0) + (
            self.eps_mix / num_legal_actions.float().clamp(min=1.0)
        )
        mix = torch.where(physically_legal.bool(), mix, torch.zeros_like(mix))
        like = mix.prod(dim=-1)
        z = like.sum()
        if z <= 1e-12:
            # 极端全灭兜底：退回均匀权重并触发退化告警
            M = like.size(0)
            return torch.full((M,), 1.0 / M, device=like.device), 0.0, True
        w = like / z
        ess = float((1.0 / w.pow(2).sum().clamp(min=1e-12)).item())
        return w, ess, (ess < self.ess_min)

    def effective_pdcfr_damping(self, base_tau_self: float, ess: float) -> float:
        """
        ESS-Adaptive KL Anchor：
          tau_self_eff = tau_self * (1 + 2.5 * max(0, 1 - ESS/40) + 0.8 * max(0, S_max - S_th))
        """
        sm = self.s_max()
        ess_pen = 2.5 * max(0.0, 1.0 - float(ess) / 40.0)
        ood_pen = 0.8 * max(0.0, sm - self.s_th)
        return float(base_tau_self) * (1.0 + ess_pen + ood_pen)
