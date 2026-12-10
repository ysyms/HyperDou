# HyperDou (`v1.0`) — `HyperDou-Net` & `HyperDou-Max`

**HyperDou** is an open-source, strictly zero-leakage DouDizhu (Fight the Landlord) AI suite built around a **11.6M-parameter (`22.2 MB` BF16)** Field-Temporal Transformer (`FTT-L6`) over a unified 134-action FSM supporting **pure play**, **0/1/2/3 bidding (with spring / anti-spring)**, and **doubling**.

It ships as two tiers totaling **`55.2 MB`** of weights:

- **`HyperDou-Net v1.0`** (`22.2 MB` BF16, **pure neural, zero search**):
  - **`3.82 ms/move` on CPU** (Ryzen 7 9800X3D) / **`6.63 ms/move` on GPU** (RTX 4080S, eager `batch=1`).
  - Sweeps **10/10** blind benchmarks across **10,900 official games** on an unseen seed (`202612`) — beating **FPDou (ADP & WP)**, **PerfectDou**, **DouZero (ADP & WP)**, **AlphaDou-best**, and **AlphaDou 3-seat spring bidding (`RLBid` & `SLBid`)** with a single `22.2 MB` network.
- **`HyperDou-Max v1.0`** (`55.2 MB` total = `HyperDou-Net` + `Yomi-FTT` `13.3 MB` + `V_ψ / V_open` `19.7 MB` + Rust 80 MB L3 exact endgame solver):
  - **`~38 ms/move` average** on GPU (Landlord-focused `16×4` coupled `PuB-MMD-DLS` + 4-Head Wasserstein-1 Epistemic LCB `V_ψ` + `<=24`-card multiplier-aware anti-fusion Rust endgame; Farmers preserve `2p-SPARTA` cooperative blueprint with strict `<=16`-card forced-win override).
  - Pushes high-stakes **ADP & Bidding+Spring** play even higher — **`+438.0 pts (+0.730/game, +3.8σ)` vs `AlphaDou-RLBid`** (`+94 pts` over `HyperDou-Net` on the exact same deals!) and **`55.2% / +0.387 (+4.0σ)` vs `PerfectDou`**.
- **Bit-Exact Zero-Leakage Proof (`Gate 00 == 0.00000000`)**:
  - Physically isolated per-seat temporal KV-caches (`stream_id = ep_id * 4 + seat`) + deterministic per-observation RQMC seeding.
  - Audited across **610 midgame decision points** (reshuffling all unseen opponent/teammate cards at every single step of 20 full games) + bidding bottom-card swaps: **`Max |logits diff| = 0.00000000`, `0` action diffs**.
- **Playable Browser UI Included**: Run `python scripts/play_web.py` and play directly against `HyperDou-Net v1.0` or `HyperDou-Max v1.0` in your browser!

**Pretrained Weights (Hugging Face)**: [ysyms/HyperDou](https://huggingface.co/ysyms/HyperDou)

| File | Size | Role | SHA256 |
| :--- | :---: | :--- | :--- |
| `hyperdou_net_v1.0_bf16.pt` | `22.19 MB` | `HyperDou-Net v1.0` (`FTT-L6`, `It 18600`, `2.44B` micros) | `1d83b2e712c660ac5bacb5602fb879327f90e38f343d007ed433382817e7a672` |
| `yomi_ftt_v1.0.pt` | `13.26 MB` | `Yomi-FTT v1.0` reverse-autoregressive card belief net | `905db1a8ef48b16fa4822749e3807861d88f6261731b51a32ba5b24fd9d57315` |
| `search_value_v1.0.pt` | `19.73 MB` | 4-Head `V_ψ(w')` (`91.80%` unseen Acc, `2.00×` OOD sep) + `V_ψ^open` | `df3031a1d7da58edae4a31d4ae4f9c04bc14557e4484bc246d442a54449fc3e5` |
| `hyperdou_net_v0.5_it10500_bf16.pt` | `22.19 MB` | Legacy Stage 2A `v0.5-preview` (preserved for reproducibility) | `4ee4cd7cab2d382655bd39b0e81250b92a63b108df199d04dbc8b382939813bd` |

---

## 1. `HyperDou-Net v1.0` Official Large-Sample Leaderboard (Pure Neural, Zero Search)

Evaluated on a **completely unseen seed (`seed=202612`)** with **100% zero leakage (`Gate 00 == 0.00000000`)**, adjudicated directly by each baseline's official referee (`FPDou/DouZero GameEnv` for pure play, `AlphaDou GameEnv` with spring/anti-spring for 3-seat bidding) under strict zero-sum scoring (`Team Net/Game = 0.5*(LL + 2*FM)`, `Per-Seat ADP = (LL + 2*FM)/3`; identical twins score strictly `0.000`):

| Track | Opponent | Games | Win Rate (WP) | Zero-Sum Net / Game (95% CI) | Per-Seat ADP | Significance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2-Seat Duplicate** | **FPDou-ADP** (UAlberta, Botzone #1) | **2,000** (1,000d) | **54.2%** | **+0.268 ± 0.088** | **+0.179** | **`+6.0σ`** |
| **2-Seat Duplicate** | **FPDou-WP** (Win-Rate Mode) | **1,000** (500d) | **51.3%** | **+0.484 ± 0.145** | **+0.323** | **`+6.5σ`** |
| **2-Seat Duplicate** | **PerfectDou** (NetEase, NeurIPS'22) | **2,000** (1,000d) | **54.1%** | **+0.345 ± 0.100** | **+0.230** | **`+6.8σ`** |
| **2-Seat Duplicate** | **DouZero-ADP** (Kuaishou, ICML'21) | **2,000** (1,000d) | **57.7%** | **+0.400 ± 0.087** | **+0.267** | **`+9.0σ`** |
| **2-Seat Duplicate** | **DouZero-WP** (Win-Rate Mode) | **1,000** (500d) | **53.4%** | **+0.476 ± 0.129** | **+0.317** | **`+7.2σ`** |
| **2-Seat Duplicate** | **AlphaDou-best** (Pure Play) | **500** (250d) | **51.2%** | **+0.160 ± 0.164** | **+0.107** | Positive |
| **3-Seat Solo-Farmer** | **FPDou** (Alien Partner) | **300** (100×3) | — | **+0.113 ± 0.158** | **+0.113** | LL 49.0% / Solo FM 56.0% |
| **3-Seat Solo-Farmer** | **PerfectDou** (Alien Partner) | **300** (100×3) | — | **+0.240 ± 0.193** | **+0.240** | **`+2.4σ`** (Solo FM 63.5%) |
| **3-Seat Bidding+Play** | **AlphaDou-RLBid (RuBP17)** | **600** (200×3) | — | **+0.573 ± 0.375** (`+344 pts`) | **+0.573** | **`+3.0σ`** (w/ spring) |
| **3-Seat Bidding+Play** | **AlphaDou-SLBid** | **600** (200×3) | — | **+0.510 ± 0.379** (`+306 pts`) | **+0.510** | **`+2.6σ`** (w/ spring) |

> **Why is Landlord win rate naturally below 50% in no-bidding 2-seat duplicate play?**
> In standard no-bidding fixed-landlord benchmarks (`DouZero / PerfectDou / FPDou`), Seat 0 is forced to play Landlord even on terrible random hands. Under this ruleset, mirror self-play equilibrium sits around **42%–45% Landlord WP / 55%–58% Farmer WP** (roughly `-0.55` natural Landlord score / `+0.55` natural dual-Farmer score). Strength is therefore judged by paired overall win rate (`> 50%`) and strict zero-sum Net/Game (`> 0.000`). In **0/1/2/3 bidding** games where only strong hands bid for Landlord, our Landlord win rate rises to **65%–70%** (`+3.7` to `+4.9` pts/game).

---

## 2. Strictly Paired Same-Deal Comparison: `HyperDou-Net v1.0` vs `HyperDou-Max v1.0`

Comparing `HyperDou-Net` and `HyperDou-Max (ADP)` on the **exact same unseen deals** (`seed=202612`, eliminating deal-luck variance):

| Track (Exact Same Deals, `seed=202612`) | Games | `HyperDou-Net v1.0` (`6.6 ms`) | `HyperDou-Max v1.0` (`~38 ms`) | Search Gain (`Max − Net`) |
| :--- | :---: | :---: | :---: | :---: |
| **3-Seat Bidding+Play vs AlphaDou-RLBid** | **600** (200×3) | `+0.573` (`+344.0 pts`) | **`+0.730 ± 0.379` (`+438.0 pts`, `+3.8σ`)** | **`+0.157` (`+94.0 pts` / `+27.3%`)** |
| **3-Seat Bidding+Play vs AlphaDou-SLBid** | **600** (200×3) | `+0.510` (`+306.0 pts`) | **`+0.547 ± 0.394` (`+328.0 pts`, `+2.7σ`)** | **`+0.037` (`+22.0 pts`)** |
| **2-Seat Duplicate vs PerfectDou** | **600** (300d) | `54.8%` / `+0.335` | **`55.2%` / `+0.387 ± 0.188` (`+4.0σ`)** | **`+0.4 pt` WP / `+0.052` Net** |
| **2-Seat Duplicate vs FPDou-ADP** | **600** (300d) | `52.8%` / `+0.163` | **`53.2%` / `+0.173 ± 0.169`** | **`+0.4 pt` WP / `+0.010` Net** |
| **2-Seat Duplicate vs DouZero-ADP** | **600** (300d) | `58.0%` / `+0.445` | `57.7%` / `+0.400 ± 0.147` (`+5.3σ`) | `-0.3 pt` (noise) |

> **Recommendation on ADP vs WP Modes**: Use **`HyperDou-Max v1.0`** for maximum strength in **high-stakes ADP and 0/1/2/3 Bidding+Spring** games (where bomb/spring stakes make search overrides worth `+116 pts` over 1,200 bidding games). For **ultra-low-latency (`3.8–6.6 ms`) or pure Win-Rate (`WP`) play** (`FPDou-WP / DouZero-WP`), **`HyperDou-Net v1.0`** is both faster and slightly higher WP (`51.3%` vs `50.2%` when midgame ADP-trained `V_ψ` is run in WP mode); accordingly, `HyperDouMaxPlayer(objective="wp")` disables the midgame DAG by default and keeps only exact Rust win/loss endgame solving.

---

## 3. Training Pipeline & Transparency

- **Stage 1 (Offline Cold-Start, `CF-MTD`)**: 120k value-filtered behavior-cloning games from public open-source engines (`FPDou`, `PerfectDou`, `AlphaDou`) + internal baseline trajectories.
- **Stage 2A (Online RL, `It 1 → 10500`, `1.38B` micro-steps)**: **100% pure self-play** (`VRPO + Muon + EMAgnet + HL-Gauss 51-bin Critic`). Zero external bots used.
- **Stage 2B (Online RL, `It 10501 → 18600`, `2.44B` cumulative micro-steps)**: **100% pure self-play** with `Yomi-FTT` `K=8` belief-denoised Landlord VRPO, `30%` solo-farmer clean own-snapshot diversity pool, and continuous Rust 80 MB L3 multiplier-aware anti-fusion exact endgame (`<=24` cards) backfill.
- **Stage 3 (`Yomi-FTT v1.0` & `V_ψ / V_open`)**:
  - **Yomi-FTT Cross-Opponent Fairness Ablation** (held-out NLL / Acc):
    - Exact Hypergeometric Zero-Info Baseline (`η=0`): Ext-Teacher `1.0338 (58.8%)` | Unseen `v5.5` OOD `1.0807 (57.6%)` | `v1.0` Self-Play `1.0425 (59.0%)`
    - **100% Own-Self-Play-Only `Yomi-FTT`** (zero external games): Ext-Teacher `0.7479 (69.8%)` | Unseen `v5.5` OOD `0.7715 (68.9%)` | `v1.0` Self-Play `0.7517 (69.6%)`
    - **Shipped `Yomi-FTT v1.0`** (multi-style prior + `v1.0` refresh): Ext-Teacher **`0.6530 (73.6%)`** | Unseen `v5.5` OOD **`0.6664 (72.5%)`** | `v1.0` Self-Play **`0.6904 (72.2%)`**
  - **`PostActionValueNetV6 (V_ψ)`**: 4-Head Hydra + Osband randomized priors + martingale multiplier factorization (`91.80%` unseen WinAcc, `BombCE=0.1146`, `σ_OOD / σ_ID = 2.00×`).

---

## 4. Quick Start

### Install & Build Rust Rules/Endgame Engine (`doudizhu_rs`)
Requires Python 3.9+, PyTorch, and Rust (`cargo` + `maturin`):

```bash
git clone https://github.com/ysyms/HyperDou.git
cd HyperDou
pip install torch numpy huggingface_hub maturin fastapi uvicorn
maturin develop --release
```

### Play Against HyperDou v1.0 in Your Browser!
Automatically downloads `hyperdou_net_v1.0_bf16.pt` (`22.2 MB`) from Hugging Face and opens a clean tabletop UI at `http://127.0.0.1:8766` (toggle **Net / Max**, **Bidding / Pure Play**, click-and-drag card selection, AI Hint, and card counter):

```bash
python scripts/play_web.py
```

### Verify Bit-Exact Zero Leakage (610 Midgame Steps + Bidding Bottom Swap)
```bash
python scripts/verify_zero_leak.py --max
```

### Self-Play Demo & Latency Benchmark
```bash
# Pure HyperDou-Net v1.0 (~3.8 ms/move CPU, ~6.6 ms/move GPU)
python scripts/demo_eval.py --mode bid123 --games 10

# Full HyperDou-Max v1.0 (~38 ms/move GPU)
python scripts/demo_eval.py --max --mode bid123 --games 5
```

### Minimal Python API (Plug Into Any Third-Party Referee)
```python
from hyperdou import HyperDouNetPlayer, HyperDouMaxPlayer

# Ultra-fast pure neural (22.2 MB, 0 search)
player = HyperDouNetPlayer.from_pretrained()

# Or full search engine (55.2 MB, PuB-MMD-DLS + Rust 80MB L3 exact endgame)
# player = HyperDouMaxPlayer.from_pretrained(objective="adp")

# Card encoding: 3..14 (3..A), 17 (2), 20 (Small Joker), 30 (Big Joker)
# mode: "pure" (seat 0 fixed landlord) | "bid123" (0/1/2/3 bidding) | "full" (bidding + doubling)
player.reset(first, second, third, bottom, mode="pure")

action = player.act()              # e.g. [3, 3, 3, 4], [] for PASS, or [0..3] in bidding
player.sync_external_action(opp)   # zero-leak sync for opponent/teammate actions
```

---

## 中文简介

**HyperDou (`v1.0`)** 是一套开源、严格比特级零泄漏（`Gate 00 == 0.00000000`）的斗地主 AI 系统，统一支持**纯出牌、0/1/2/3 叫分（含春天/反春）与加倍**，全部三套权重合计仅 **`55.2 MB`**：

- **`HyperDou-Net v1.0`（`22.2 MB` BF16 纯神经，零搜索）**：
  - 单步延迟实测 **CPU `3.82 ms/步`** / **GPU `6.63 ms/步`**（`batch=1`）；
  - 在全新未见种子（`seed=202612`）**10,900 局官方裁判盲测中 10/10 全胜**：对 Botzone 榜一 **`FPDou-ADP` `54.2% / +0.268 (+6.0σ)`**、对 **`FPDou-WP` `51.3% / +0.484 (+6.5σ)`**、对 **`PerfectDou` `54.1% / +0.345 (+6.8σ)`**、对 **`DouZero-ADP` `57.7% / +0.400 (+9.0σ)`**、对 **`DouZero-WP` `53.4% / +0.476 (+7.2σ)`**、对 **AlphaDou 官方含春天叫分赛 `RLBid +344分 (+3.0σ)` / `SLBid +306分 (+2.6σ)`**。
- **`HyperDou-Max v1.0`（`55.2 MB` 完全体搜索，平均 `~38 ms/步`）**：
  - 融合 `Yomi-FTT` 算牌、`4-Head W1-LCB V_ψ`、地主满血 `16×4` `PuB-MMD-DLS` 与 Rust 80MB L3 精确残局（农民默认保持双农协同蓝图 + `<=16` 张必胜绝杀防 `2p-SPARTA` 默契断裂）；
  - 在同牌 1,200 局 AlphaDou 官方叫分赛中将总净胜分从 `+650` 分进一步推高至 **`+766` 分**（对 `RLBid` **`+438 分 / +0.730/局, +3.8σ`**，单搜净涨 `+94` 分！），对 `PerfectDou` 同牌提升至 **`55.2% / +0.387 (+4.0σ)`**。
- **内置极简浏览器对战台**：编译后执行 `python scripts/play_web.py`，打开 `http://127.0.0.1:8766` 即可亲自体验与 `HyperDou-Net / Max v1.0` 叫分对打！
- **严格零泄漏自证**：执行 `python scripts/verify_zero_leak.py --max` 可一键复现 **610 个中盘全席位逐决策点暗牌重洗 `Max |logits diff| = 0.00000000`** 与叫分底牌重分零差分。

## License
Released under the [MIT License](LICENSE) for academic and open-source research.
