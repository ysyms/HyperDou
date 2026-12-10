"""
HyperDou v6: 51 分箱 Symlog HL-Gauss 分类分布式价值模块
- 严格遵循 ICML 2024《Stop Regressing》(arXiv:2403.03950) HL-Gauss 高斯直方图分类损失
- 严格遵守 Gate 03 数学无偏性约束：
    先在每个分箱用 symexp(c_m) 映射回线性分值空间求单动作期望 Q_linear = sum_m p_m * symexp(c_m)，
    绝不在 symlog 压缩空间求策略加权平均后再统一 symexp（避免凹函数 Jensen 偏差扭曲高倍炸弹期望）！
- 从同一套 51 分箱概率分布无痛解析：
    1) 线性期望分差 ADP (Q_linear)
    2) 胜率 WP (P(score > 0))
    3) 左尾条件风险价值 CVaR_alpha (用于叫分/防炸弹风控软校准)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(y: torch.Tensor) -> torch.Tensor:
    return torch.sign(y) * torch.expm1(torch.abs(y).clamp(max=12.0))


class SymlogHLGauss(nn.Module):
    """
    51 分箱 Symlog HL-Gauss 分布式价值编解码器。
    默认线性值域 [-64.0, +64.0] -> symlog 空间 [-4.1744, +4.1744]。
    """

    def __init__(self, num_bins: int = 51, vmax_raw: float = 64.0, sigma_ratio: float = 0.65):
        super().__init__()
        assert num_bins >= 11 and num_bins % 2 == 1, "num_bins 须为 >=11 的奇数以精确包含 0 分中心箱"
        self.num_bins = num_bins
        self.vmax_raw = float(vmax_raw)
        self.vmax_sym = math.log1p(self.vmax_raw)

        # num_bins 个箱 -> num_bins + 1 条边界，箱宽 w
        edges = torch.linspace(-self.vmax_sym, self.vmax_sym, num_bins + 1, dtype=torch.float32)
        centers_sym = 0.5 * (edges[:-1] + edges[1:])
        centers_lin = symexp(centers_sym)
        bin_width = float((2.0 * self.vmax_sym) / num_bins)
        sigma = float(sigma_ratio * bin_width)

        self.bin_width = bin_width
        self.sigma = sigma
        self.inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

        # 胜率权重：中心 > 0 为 1.0，中心 == 0 为 0.5，中心 < 0 为 0.0
        wp_weights = torch.where(
            centers_sym > 1e-6,
            torch.ones_like(centers_sym),
            torch.where(centers_sym < -1e-6, torch.zeros_like(centers_sym), torch.full_like(centers_sym, 0.5)),
        )

        self.register_buffer("edges_sym", edges)
        self.register_buffer("centers_sym", centers_sym)
        self.register_buffer("centers_lin", centers_lin)
        self.register_buffer("wp_weights", wp_weights)

    @torch.no_grad()
    def encode_target_probs(self, target_raw: torch.Tensor) -> torch.Tensor:
        """
        将任意形状 [...] 的标量线性目标分值转为 [..., num_bins] 的 HL-Gauss 软概率分布。
        """
        y_sym = symlog(target_raw.float()).clamp(-self.vmax_sym, self.vmax_sym)
        # [..., 1] vs [num_bins + 1]
        cdf = 0.5 * (1.0 + torch.erf((self.edges_sym - y_sym.unsqueeze(-1)) * self.inv_sqrt2_sigma))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        z = probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs / z

    def loss(self, logits: torch.Tensor, target_raw: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        """
        logits: [..., num_bins]
        target_raw: [...] (原始线性分值，如 -64..+64)
        """
        target_probs = self.encode_target_probs(target_raw)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        ce = -(target_probs * log_probs).sum(dim=-1)
        if reduction == "mean":
            return ce.mean()
        if reduction == "none":
            return ce
        return ce.sum()

    def decode_linear_q(self, logits: torch.Tensor) -> torch.Tensor:
        """
        严格逐分箱 symexp 线性还原期望值：
        Q_linear = sum_m softmax(logits)_m * symexp(c_m)
        （双峰重尾分布下数学零 Jensen 偏差！）
        """
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.centers_lin).sum(dim=-1)

    def decode_wp(self, logits: torch.Tensor) -> torch.Tensor:
        """从同一 51 分箱分布解析胜率 P(score > 0) in [0, 1]"""
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.wp_weights).sum(dim=-1)

    def decode_cvar(self, logits: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
        """
        解析最差 alpha (默认 25%) 左尾条件风险价值 CVaR_alpha（在线性分值空间）。
        logits: [..., num_bins] -> [...]
        """
        assert 0.0 < alpha <= 1.0
        probs = F.softmax(logits.float(), dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        prev_cdf = cdf - probs
        # 每个分箱落入 [0, alpha] 左尾的概率质量
        tail_mass = (cdf.clamp(max=alpha) - prev_cdf.clamp(max=alpha)).clamp(min=0.0)
        return (tail_mass * self.centers_lin).sum(dim=-1) / alpha

    def boundary_mass(self, logits: torch.Tensor) -> torch.Tensor:
        """Gate 03 监控指标：第 0 号与最末号边界分箱的概率质量之和均值（健康 < 1.5%）"""
        probs = F.softmax(logits.float(), dim=-1)
        return (probs[..., 0] + probs[..., -1]).mean()

    def expected_v_pi(
        self,
        q_logits: torch.Tensor,
        pi_probs: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        VRPO 全动作策略期望基线：
        q_logits: [..., A, num_bins]
        pi_probs: [..., A]（合法动作上求和为 1）
        legal_mask: [..., A] bool
        返回: (q_linear [..., A], v_pi [...])
        """
        q_lin = self.decode_linear_q(q_logits)
        q_masked = torch.where(legal_mask, q_lin, torch.zeros_like(q_lin))
        v_pi = (pi_probs.float() * q_masked).sum(dim=-1)
        return q_masked, v_pi
