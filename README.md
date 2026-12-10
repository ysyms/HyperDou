# HyperDou-Net (`v0.5-preview`)

**HyperDou-Net** is an open-source, **11.6M-parameter (22.2 MB BF16)** pure neural DouDizhu (Fight the Landlord) model trained with **1.376B micro-steps** of Stage 2A pure self-play (`VRPO + Muon + EMAgnet`) over a unified 134-action FSM supporting **pure play**, **0/1/2/3 bidding**, and **doubling**.

- **Zero Test-Time Search**: `< 1–3 ms/move` on GPU (`8–15 ms` on CPU), single `22.2 MB` checkpoint.
- **Bit-Exact Zero-Leakage Guarantee (`Gate 00`)**: Strictly isolated per-seat temporal KV-caches (`stream_id = ep_id * 4 + seat`). Shuffling opponents' hidden cards or hidden bottom cards during bidding yields `Max |logits diff| == 0.00000000` (independently verifiable in 5 seconds via `scripts/verify_zero_leak.py`).
- **Pretrained Weights (Hugging Face)**: [ysyms/HyperDou](https://huggingface.co/ysyms/HyperDou) (`hyperdou_net_v0.5_it10500_bf16.pt`, SHA256: `4ee4cd7cab2d382655bd39b0e81250b92a63b108df199d04dbc8b382939813bd`).

> **Preview Notice / 预览版说明**: This `v0.5-preview` release provides the **Stage 2A (`It 10500`) pure neural blueprint (`HyperDou-Net`)** for independent community testing and third-party benchmarking. The full `v1.0` release—including **Stage 2B** (Yomi-FTT belief-denoised Landlord VRPO + exact anti-fusion endgame backfill) and **HyperDou-Max** (belief-guided midgame search + exact endgame solver + Auction-CFR+)—is currently in training.

---

## Independent Benchmark Results (`v0.5-preview`, Pure Neural, Zero Search)

All matches below were evaluated with **100% zero leakage (`Gate 00A–00E == 0.00000000`)**, adjudicated by each opponent's official environment under strict zero-sum scoring (team net = `0.5 * (LL + 2 * FM)`, per-seat ADP = `(LL + 2 * FM) / 3`; identical twins score strictly `0.000`):

| Track | Opponent | Games | Win Rate | Zero-Sum Net / Game | Per-Seat ADP | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **2-Seat Duplicate** | **FPDou** (Botzone #1) | 200 (100 deals) | **52.5%** | **+0.150 ± 0.262** | **+0.100** | LL 44.0% / FM 61.0% |
| **2-Seat Duplicate** | **PerfectDou** (NetEase) | 200 (100 deals) | **54.5%** | **+0.500 ± 0.393** | **+0.333** | Statistically significant (`+2.5σ`); LL 46.0% (`+0.14`) |
| **2-Seat Duplicate** | **DouZero-ADP** (Kuaishou) | 200 (100 deals) | **58.0%** | **+0.470 ± 0.313** | **+0.313** | Statistically significant (`+3.0σ`); FM 69.0% |
| **3-Seat Bidding+Play** | **AlphaDou-RLBid (RuBP17)** | 300 (100×3) | — | **+0.223 ± 0.521** | **+0.223** | `+67.0` total net pts; official AlphaDou referee w/ spring |
| **3-Seat Bidding+Play** | **AlphaDou-SLBid** | 300 (100×3) | — | **+0.213 ± 0.534** | **+0.213** | `+64.0` total net pts; official AlphaDou referee w/ spring |
| **3-Seat Solo-Farmer** | **FPDou** (alien partner) | 120 (40×3) | — | **+0.200 ± 0.238** | **+0.200** | Solo D/U 60.0% — zero secret-handshake overfitting |
| **3-Seat Solo-Farmer** | **PerfectDou** (alien partner) | 120 (40×3) | — | **+0.417 ± 0.468** | **+0.417** | Solo D/U 62.5%, LL 45.0% (`+0.30`) |

### Training Transparency
- **Stage 1 (Offline Cold-Start)**: 120k games of value-filtered behavior cloning (`CF-MTD`) using public open-source engines (`FPDou`, `PerfectDou`, `AlphaDou`) + internal baseline trajectories.
- **Stage 2A (Online RL, `It 1 → 10500`, 1.376B micro-steps)**: **100% pure self-play** (`VRPO + Muon + EMAgnet`). Zero external bots were used during online RL; `FPDou`, `PerfectDou`, `DouZero-ADP`, and `AlphaDou` served strictly as blind test-time evaluators.

---

## Quick Start (For Independent Testing)

### 1. Install Dependencies & Build Rust Rules Engine (`doudizhu_rs`)
Requires Python 3.9+, PyTorch, and Rust (`cargo` + `maturin`):

```bash
git clone https://github.com/ysyms/HyperDou.git
cd HyperDou
pip install torch numpy huggingface_hub maturin
maturin develop --release
```

### 2. Verify Bit-Exact Zero Leakage (`Gate 00`)
Downloads `hyperdou_net_v0.5_it10500_bf16.pt` (22.2 MB) from Hugging Face and verifies `Max |logits diff| == 0.00000000` under hidden-card & bottom-card permutation:

```bash
python scripts/verify_zero_leak.py
```

### 3. Run Self-Play Demo & Latency Check

```bash
python scripts/demo_eval.py --mode bid123
```

### 4. Minimal Python API (Plug Into Any Third-Party Referee)

```python
from hyperdou import HyperDouNetPlayer

player = HyperDouNetPlayer.from_pretrained()  # loads ysyms/HyperDou (22.2 MB BF16)

# Card encoding: 3..14 (3..A), 17 (2), 20 (Small Joker), 30 (Big Joker)
# mode: "pure" (seat 0 fixed landlord) | "bid123" (0/1/2/3 bidding) | "full" (bidding + doubling)
player.reset(first, second, third, bottom, mode="pure")

# On Hero's turn:
action = player.act()              # returns e.g. [3, 3, 3, 5] or [] for PASS (or [0..3] in bidding)
# On opponent/teammate's turn:
player.sync_external_action(opp_action)
```

---

## 中文简介

**HyperDou-Net (`v0.5-preview`)** 是一个开源的纯神经网络斗地主模型（`11.6M` 参数，BF16 权重仅 **`22.2 MB`**，零搜索，GPU 推理 `< 1–3 ms/步`），统一支持**纯出牌、0/1/2/3 叫分与加倍**。

- **当前定位**：本次先公开 **Stage 2A (`It 10500`, 13.76 亿微步纯自博弈)** 的纯神经预览版权重，方便社区和第三方独立复现与盲测；**Stage 2B 破壁反哺**与**`HyperDou-Max` 搜索完全体（`v1.0`）** 正在训练与集成中。
- **零泄漏自证**：内置 `scripts/verify_zero_leak.py`，可在 5 秒内复现对手暗牌及叫分底牌重分 **`Max |logits diff| == 0.00000000`**。
- **训练披露**：Stage 1 冷启动使用了公开开源引擎离线对局，Stage 2A 在线强化学习全程 **100% 纯自博弈**（零外部对手刷分）。

## License
Released under the [MIT License](LICENSE) for academic and open-source research.
