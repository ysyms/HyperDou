"""HyperDou v1.0 Interactive Web UI (FastAPI + Rust doudizhu_rs + HyperDou-Net / HyperDou-Max).

Runs cleanly on CPU by default (~7 ms/move for HyperDou-Net v1.0) so it never contends with
background GPU training/evaluation, with optional --gpu flag.
Launch:
    python web_ui_v6.py --port 8766
Then open http://127.0.0.1:8766
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import doudizhu_rs
from huggingface_hub import hf_hub_download
from hyperdou.ftt_model import FTTActorV6
from hyperdou.pub_mmd_dls import PubMmdDlsAdapter

ALL_CARDS = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]
RANK_ORDER = [30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]
SUITS = ["S", "H", "C", "D"]  # ♠ ♥ ♣ ♦


def _resolve_weight(filename: str) -> Path:
    local = ROOT / "checkpoints" / filename
    if local.exists():
        return local
    return Path(hf_hub_download(repo_id="ysyms/HyperDou", filename=filename))


def build_suited_deck(rng: random.Random) -> List[Dict]:
    cards = []
    cid = 0
    for r in list(range(3, 15)) + [17]:
        for s in SUITS:
            cards.append({"id": cid, "rank": r, "suit": s})
            cid += 1
    cards.append({"id": cid, "rank": 20, "suit": "SJ"})
    cards.append({"id": cid + 1, "rank": 30, "suit": "BJ"})
    rng.shuffle(cards)
    return cards


def sort_suited_cards(cards: List[Dict]) -> List[Dict]:
    rank_pos = {r: i for i, r in enumerate(RANK_ORDER)}
    suit_pos = {"BJ": 0, "SJ": 1, "S": 2, "H": 3, "C": 4, "D": 5}
    return sorted(cards, key=lambda c: (rank_pos.get(c["rank"], 99), suit_pos.get(c["suit"], 9), c["id"]))


class ZeroLeakNetRuntime:
    """Physically 3-seat isolated HyperDou-Net v1.0 runtime (zero leakage, ~7 ms/move on CPU)."""

    def __init__(self, actor: FTTActorV6, device: torch.device):
        self.actor = actor
        self.device = device
        self.env = doudizhu_rs.FttSingleEnvV6()
        self.caches = None

    def reset(self, first: List[int], second: List[int], third: List[int], bottom: List[int], mode: str) -> None:
        self.env.reset_with_cards(first, second, third, bottom, mode=mode)
        self.caches = [
            self.actor.init_kv_caches(1, device=self.device, dtype=torch.float32, use_fp8=False)
            for _ in range(3)
        ]

    @torch.inference_mode()
    def _step_micro_on(self, env_obj, caches_obj, own_seat_only: Optional[int] = None) -> int:
        obs_b, glob_b, mask_b, ep_id, _, _ = env_obj.observe()
        obs_t = torch.from_numpy(np.frombuffer(obs_b, dtype=np.uint8).reshape(1, 15, 8).copy()).to(self.device)
        glob_t = torch.from_numpy(np.frombuffer(glob_b, dtype=np.uint8).reshape(1, 30).copy()).to(self.device)
        mask_t = torch.from_numpy(np.frombuffer(mask_b, dtype=np.uint8).reshape(1, 134).copy()).bool().to(self.device)
        ep_t = torch.tensor([int(ep_id)], dtype=torch.long, device=self.device)
        seat = int(glob_t[0, 4].item())
        lg = self.actor.forward_step(obs_t, glob_t, caches_obj[seat], ep_t, legal_mask=mask_t)
        if own_seat_only is None:
            for s in range(3):
                if s != seat:
                    FTTActorV6.advance_caches_empty(caches_obj[s], steps=1)
        return int(lg.float().masked_fill(~mask_t, -1e9)[0].argmax().item())

    @torch.inference_mode()
    def act_ai(self) -> List[int]:
        while not self.env.done:
            aid = self._step_micro_on(self.env, self.caches)
            committed, _, mv = self.env.step_micro(aid)
            if committed:
                return [int(c) for c in mv]
        return []

    def sync_external(self, action: List[int], advance_own_seat: Optional[int] = None) -> None:
        if self.env.done:
            return
        mids = self.env.encode_external_macro([int(c) for c in action])
        for mid in mids:
            if advance_own_seat is not None:
                # Keep human's isolated cache valid for /api/hint while strictly advancing empty on other seats
                self._step_micro_on(self.env, self.caches)
            else:
                for s in range(3):
                    FTTActorV6.advance_caches_empty(self.caches[s], steps=1)
            self.env.step_micro(int(mid))

    @torch.inference_mode()
    def hint_for_current(self) -> List[int]:
        if self.env.done:
            return []
        e_clone = self.env.clone_env()
        _, glob_b, _, _, _, _ = e_clone.observe()
        seat = int(np.frombuffer(glob_b, dtype=np.uint8)[4])
        c_clone = [copy.deepcopy(self.caches[seat]) if s == seat else None for s in range(3)]
        while not e_clone.done:
            aid = self._step_micro_on(e_clone, c_clone, own_seat_only=seat)
            committed, _, mv = e_clone.step_micro(aid)
            if committed:
                return [int(c) for c in mv]
        return []


class GameSession:
    def __init__(self, device: torch.device):
        self.device = device
        self.lock = threading.Lock()
        self.actor_ckpt = _resolve_weight("hyperdou_net_v1.0_bf16.pt")
        ck = torch.load(str(self.actor_ckpt), map_location=device, weights_only=False)
        self.actor = FTTActorV6(**ck["actor_cfg"]).to(device).eval()
        self.actor.load_state_dict(ck.get("eval_ema", ck.get("actor")), strict=True)
        self.net_ai = ZeroLeakNetRuntime(self.actor, device)
        self.hint_net = ZeroLeakNetRuntime(self.actor, device)
        self.max_adapter: Optional[PubMmdDlsAdapter] = None
        self._max_loaded = False

        self.mode = "bid123"
        self.ai_engine = "net"  # "net" | "max"
        self.human_seat = 0
        self.rs_env = None
        self.suited_hands: List[List[Dict]] = [[], [], []]
        self.suited_bottom: List[Dict] = []
        self.last_play_by_seat: List[Optional[Dict]] = [None, None, None]
        self.bid_history: List[Dict] = []
        self.played_counts: Counter = Counter()
        self.last_ai_ms: float = 0.0
        self.last_ai_tag: str = ""
        self.move_seq: int = 0
        self.new_game(mode="bid123", ai_engine="net", seat_pref="random")

    def _ensure_max_loaded(self) -> None:
        if self._max_loaded:
            return
        yomi_p = _resolve_weight("yomi_ftt_v1.0.pt")
        sv_p = _resolve_weight("search_value_v1.0.pt")
        self.max_adapter = PubMmdDlsAdapter(
            v6_ckpt_path=self.actor_ckpt,
            yomi_ckpt_path=yomi_p,
            device=self.device,
            v6_key="eval_ema",
            critic_ckpt_path=None,
            search_value_ckpt_path=sv_p,
            endgame_cards=24,
            beta_ep=0.5,
            score_mode="exponential",
            objective="adp",
            use_antifusion_eg=True,
            enable_midgame_dag=True,
            farmer_search_mode="strict_eg16",
        )
        self._max_loaded = True

    def new_game(self, mode: str = "bid123", ai_engine: str = "net", seat_pref: str = "random") -> Dict:
        with self.lock:
            self.mode = mode if mode in ("bid123", "pure") else "bid123"
            self.ai_engine = ai_engine if ai_engine in ("net", "max") else "net"
            if self.ai_engine == "max":
                self._ensure_max_loaded()

            rng = random.Random()
            deck = build_suited_deck(rng)
            s_hands = [sort_suited_cards(deck[0:17]), sort_suited_cards(deck[17:34]), sort_suited_cards(deck[34:51])]
            s_bot = sort_suited_cards(deck[51:54])

            first = sorted(c["rank"] for c in s_hands[0])
            second = sorted(c["rank"] for c in s_hands[1])
            third = sorted(c["rank"] for c in s_hands[2])
            bottom = sorted(c["rank"] for c in s_bot)

            if self.mode == "pure":
                if seat_pref == "landlord":
                    self.human_seat = 0
                elif seat_pref == "down":
                    self.human_seat = 1
                elif seat_pref == "up":
                    self.human_seat = 2
                else:
                    self.human_seat = rng.choice([0, 1, 2])
                self.rs_env = doudizhu_rs.DouDizhuEnv(
                    enable_double=False, allow_super_double=False, score_mode="exponential", seed=rng.randint(1, 10**9)
                )
                self.rs_env.reset_with_cards(first, second, third, bottom)
                self.rs_env.step([3])
                s_hands[0] = sort_suited_cards(s_hands[0] + s_bot)
            else:
                if seat_pref == "first":
                    self.human_seat = 0
                elif seat_pref == "second":
                    self.human_seat = 1
                elif seat_pref == "third":
                    self.human_seat = 2
                else:
                    self.human_seat = rng.choice([0, 1, 2])
                self.rs_env = doudizhu_rs.DouDizhuEnv(
                    enable_double=False, allow_super_double=False, score_mode="alphadou", seed=rng.randint(1, 10**9)
                )
                self.rs_env.reset_with_cards(first, second, third, bottom)

            self.suited_hands = s_hands
            self.suited_bottom = s_bot
            self.last_play_by_seat = [None, None, None]
            self.bid_history = []
            self.played_counts = Counter()
            self.last_ai_ms = 0.0
            self.last_ai_tag = ""
            self.move_seq = 0

            self.net_ai.reset(first, second, third, bottom, mode=self.mode)
            self.hint_net.reset(first, second, third, bottom, mode=self.mode)
            if self.max_adapter is not None:
                if self.mode == "pure":
                    self.max_adapter.score_mode = "exponential"
                    self.max_adapter.reset_pure_play(first, second, third, bottom)
                else:
                    self.max_adapter.score_mode = "alphadou"
                    self.max_adapter.ftt_env.reset_with_cards(first, second, third, bottom, mode="bid123")
                    self.max_adapter.rs_env.reset_with_cards(first, second, third, bottom)
                    self.max_adapter.caches_by_seat = [
                        self.max_adapter.actor.init_kv_caches(1, device=self.device, dtype=torch.float32, use_fp8=False)
                        for _ in range(3)
                    ]
                    self.max_adapter.calibrator.reset_episode()
                    self.max_adapter._just_acted = None

            return self._snapshot_unlocked()

    def _consume_suited_cards(self, seat: int, ranks: List[int], chosen_ids: Optional[List[int]] = None) -> List[Dict]:
        hand = self.suited_hands[seat]
        if chosen_ids is not None:
            id_set = set(chosen_ids)
            picked = [c for c in hand if c["id"] in id_set]
            if sorted(c["rank"] for c in picked) == sorted(ranks):
                self.suited_hands[seat] = [c for c in hand if c["id"] not in id_set]
                return sort_suited_cards(picked)
        need = Counter(ranks)
        picked = []
        rem = []
        for c in hand:
            if need[c["rank"]] > 0:
                picked.append(c)
                need[c["rank"]] -= 1
            else:
                rem.append(c)
        self.suited_hands[seat] = rem
        return sort_suited_cards(picked)

    def _apply_committed_move(self, seat: int, move: List[int], chosen_ids: Optional[List[int]] = None) -> None:
        was_bidding = (self.rs_env.phase == "bidding")
        self.rs_env.step(move)
        self.move_seq += 1
        if was_bidding:
            bid_val = move[0] if move else 0
            self.bid_history.append({"seat": seat, "bid": bid_val})
            self.last_play_by_seat[seat] = {"type": "bid", "bid": bid_val, "cards": [], "seq": self.move_seq}
            # If bidding just finished (and not draw), append bottom cards to landlord's suited hand
            if self.rs_env.phase == "playing":
                ll_seat = next(s for s, r in enumerate(self.rs_env.seat_roles) if r == "landlord")
                self.suited_hands[ll_seat] = sort_suited_cards(self.suited_hands[ll_seat] + self.suited_bottom)
                # Clear bid bubbles cleanly so table is fresh for play
                self.last_play_by_seat = [None, None, None]
        else:
            if move:
                # Fresh lead after two passes: clear stale "不要" pills on the other seats
                if all((self.last_play_by_seat[s] or {}).get("type") == "pass" for s in range(3) if s != seat):
                    for s in range(3):
                        if s != seat:
                            self.last_play_by_seat[s] = None
                picked = self._consume_suited_cards(seat, move, chosen_ids=chosen_ids)
                for r in move:
                    self.played_counts[r] += 1
                self.last_play_by_seat[seat] = {"type": "play", "cards": picked, "ranks": list(move), "seq": self.move_seq}
            else:
                self.last_play_by_seat[seat] = {"type": "pass", "cards": [], "ranks": [], "seq": self.move_seq}

    def human_action(self, ranks: List[int], card_ids: Optional[List[int]] = None) -> Dict:
        with self.lock:
            if self.rs_env.is_over:
                raise HTTPException(400, "牌局已结束")
            if self.rs_env.acting_seat != self.human_seat:
                raise HTTPException(400, "当前未轮到你行动")
            target = sorted(int(r) for r in ranks)
            legal_sorted = [sorted(int(c) for c in m) for m in self.rs_env.legal_actions()]
            if target not in legal_sorted:
                raise HTTPException(400, "不合法的牌型或无法压过上家")
            # Match exact action ordering from legal_actions
            exact_mv = next(m for m in self.rs_env.legal_actions() if sorted(int(c) for c in m) == target)
            exact_mv = [int(c) for c in exact_mv]

            # Sync zero-leak AI engines (never peeking at Human's hand!)
            self.net_ai.sync_external(exact_mv, advance_own_seat=None)
            self.hint_net.sync_external(exact_mv, advance_own_seat=self.human_seat)
            if self.max_adapter is not None:
                self.max_adapter.sync_move(exact_mv)
            self._apply_committed_move(self.human_seat, exact_mv, chosen_ids=card_ids)
            return self._snapshot_unlocked()

    def ai_step(self) -> Dict:
        with self.lock:
            if self.rs_env.is_over:
                return self._snapshot_unlocked()
            seat = int(self.rs_env.acting_seat)
            if seat == self.human_seat:
                return self._snapshot_unlocked()

            t0 = time.perf_counter()
            if self.ai_engine == "max" and self.max_adapter is not None and self.rs_env.phase == "playing":
                # Keep net_ai synced as backup/bidding, run full HyperDou-Max for play!
                mv = self.max_adapter.observe_and_act()
                self.max_adapter._just_acted = None
                self.net_ai.sync_external(mv, advance_own_seat=None)
                self.hint_net.sync_external(mv, advance_own_seat=None)
                self.last_ai_tag = "Max"
            else:
                mv = self.net_ai.act_ai()
                self.hint_net.sync_external(mv, advance_own_seat=None)
                if self.max_adapter is not None:
                    self.max_adapter.sync_move(mv)
                self.last_ai_tag = "Net"
            self.last_ai_ms = (time.perf_counter() - t0) * 1000.0
            self._apply_committed_move(seat, [int(c) for c in mv])
            return self._snapshot_unlocked()

    def get_hint(self) -> Dict:
        with self.lock:
            if self.rs_env.is_over or self.rs_env.acting_seat != self.human_seat:
                return {"move": [], "alternatives": []}
            rec = sorted(self.hint_net.hint_for_current())
            legal = [sorted(int(c) for c in m) for m in self.rs_env.legal_actions()]
            if rec not in legal and legal:
                rec = legal[0]
            # Provide clean alternatives (non-pass plays sorted short->long) for repeated clicks
            alts = [rec] + [m for m in legal if m != rec and len(m) > 0][:6]
            return {"move": rec, "alternatives": alts}

    def set_engine(self, ai_engine: str) -> Dict:
        with self.lock:
            if ai_engine in ("net", "max"):
                if ai_engine == "max" and not self._max_loaded:
                    # Only load cleanly on next new game to keep KV caches aligned
                    self._ensure_max_loaded()
                self.ai_engine = ai_engine
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> Dict:
        hs = self.human_seat
        right_seat = (hs + 1) % 3  # 下家 (next clockwise)
        left_seat = (hs + 2) % 3   # 上家 (prev clockwise)
        phase = str(self.rs_env.phase)
        is_over = bool(self.rs_env.is_over)
        bottom_revealed = (phase != "bidding") and (not bool(self.rs_env.is_draw))

        # Public remaining card counter (all unseen cards NOT in human hand and NOT played yet)
        total_deck = Counter(ALL_CARDS)
        human_cnt = Counter(c["rank"] for c in self.suited_hands[hs])
        unseen = {}
        for r in RANK_ORDER:
            unseen[str(r)] = max(0, total_deck[r] - self.played_counts[r] - human_cnt[r])

        roles = list(self.rs_env.seat_roles) if phase != "bidding" else ["", "", ""]
        scores = [float(x) for x in self.rs_env.seat_scores] if is_over else [0.0, 0.0, 0.0]

        def seat_view(s: int, reveal: bool) -> Dict:
            return {
                "seat": s,
                "role": roles[s] if s < len(roles) else "",
                "count": len(self.suited_hands[s]),
                "cards": self.suited_hands[s] if reveal else [],
                "last": self.last_play_by_seat[s],
                "score": scores[s],
                "is_acting": (not is_over) and (int(self.rs_env.acting_seat) == s),
            }

        legal_now = []
        if (not is_over) and (int(self.rs_env.acting_seat) == hs):
            legal_now = [sorted(int(c) for c in m) for m in self.rs_env.legal_actions()]

        bomb_num = int(self.rs_env.bomb_num)
        bid = int(self.rs_env.highest_bid)
        if self.mode == "pure":
            mult = 1 << min(bomb_num, 8)
        else:
            k = bomb_num + (1 if bool(self.rs_env.spring) else 0)
            mult = 1 if k == 0 else (2 * k)

        return {
            "mode": self.mode,
            "ai_engine": self.ai_engine,
            "phase": phase,
            "is_over": is_over,
            "is_draw": bool(self.rs_env.is_draw),
            "winner": self.rs_env.winner,
            "spring": bool(self.rs_env.spring),
            "highest_bid": bid,
            "bomb_num": bomb_num,
            "multiplier": mult,
            "human_seat": hs,
            "acting_seat": int(self.rs_env.acting_seat) if not is_over else -1,
            "is_human_turn": (not is_over) and (int(self.rs_env.acting_seat) == hs),
            "bottom_revealed": bottom_revealed,
            "bottom": self.suited_bottom if bottom_revealed else [],
            "me": seat_view(hs, True),
            "right": seat_view(right_seat, is_over),
            "left": seat_view(left_seat, is_over),
            "legal_actions": legal_now,
            "can_pass": [] in legal_now,
            "unseen_counter": unseen,
            "last_ai_ms": round(self.last_ai_ms, 1),
            "last_ai_tag": self.last_ai_tag,
            "bid_history": self.bid_history,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HyperDou v1.0 对战台</title>
<style>
  :root {
    --bg-0: #0a1713;
    --bg-1: #10261f;
    --bg-2: #16332a;
    --panel: rgba(10, 22, 18, 0.72);
    --line: rgba(255, 255, 255, 0.11);
    --text: #eef3f0;
    --muted: #8ea59b;
    --accent: #e5b869;
    --accent-bg: rgba(229, 184, 105, 0.16);
    --red: #d94343;
    --ink: #17201d;
    --card: #faf8f2;
    --card-border: #d7d2c5;
    --btn: #1f3d33;
    --btn-hover: #295043;
    --primary: #d9a74f;
    --primary-text: #16140f;
  }
  * { box-sizing: border-box; user-select: none; -webkit-user-select: none; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: radial-gradient(ellipse at 50% 42%, var(--bg-2) 0%, var(--bg-1) 52%, var(--bg-0) 100%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  .app {
    display: grid;
    grid-template-rows: 48px auto 1fr auto;
    height: 100vh;
    width: 100vw;
  }

  /* 顶部极简控制栏 */
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 18px;
    background: rgba(8, 18, 14, 0.78);
    border-bottom: 1px solid var(--line);
    backdrop-filter: blur(8px);
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: 14px; letter-spacing: .3px; }
  .brand-tag {
    font-size: 11px; padding: 2px 7px; border-radius: 999px;
    background: var(--accent-bg); color: var(--accent); border: 1px solid rgba(229,184,105,.35);
    font-weight: 600;
  }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .seg {
    display: inline-flex; background: rgba(255,255,255,.05); border: 1px solid var(--line);
    border-radius: 7px; padding: 2px; gap: 2px;
  }
  .seg button {
    border: none; background: transparent; color: var(--muted); font-size: 12px;
    padding: 4px 10px; border-radius: 5px; cursor: pointer; transition: .15s;
  }
  .seg button.active { background: rgba(255,255,255,.14); color: var(--text); font-weight: 600; }
  select.mini-sel {
    background: rgba(255,255,255,.06); color: var(--text); border: 1px solid var(--line);
    border-radius: 7px; padding: 4px 8px; font-size: 12px; outline: none; cursor: pointer;
  }
  select.mini-sel option { background: #10261f; color: #eef3f0; }
  .btn-top {
    border: 1px solid var(--line); background: var(--btn); color: var(--text);
    border-radius: 7px; padding: 5px 12px; font-size: 12px; cursor: pointer; transition: .15s;
  }
  .btn-top:hover { background: var(--btn-hover); }

  /* 顶部公开信息条：底牌 + 倍率 + 记牌器 */
  .infobar {
    display: flex; align-items: center; justify-content: center; gap: 18px;
    padding: 8px 16px 4px; flex-wrap: wrap;
  }
  .bottom-box {
    display: flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--line);
  }
  .bottom-label { font-size: 11px; color: var(--muted); margin-right: 2px; }
  .meta-pill {
    display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted);
    padding: 5px 12px; border-radius: 10px; background: var(--panel); border: 1px solid var(--line);
  }
  .meta-pill b { color: var(--accent); font-weight: 650; }

  .counter-strip {
    display: flex; align-items: center; gap: 2px;
    padding: 3px 8px; border-radius: 10px; background: var(--panel); border: 1px solid var(--line);
  }
  .cnt-cell {
    display: flex; flex-direction: column; align-items: center; min-width: 22px; padding: 1px 2px;
  }
  .cnt-r { font-size: 10px; color: var(--muted); line-height: 1.1; }
  .cnt-n { font-size: 12px; font-weight: 650; color: var(--text); line-height: 1.25; }
  .cnt-n.zero { color: rgba(255,255,255,.18); font-weight: 400; }
  .cnt-n.hot { color: var(--accent); }

  /* 中间牌桌 */
  .table {
    position: relative;
    display: grid;
    grid-template-columns: 230px 1fr 230px;
    align-items: center;
    padding: 6px 22px;
    min-height: 0;
  }
  .ai-side {
    display: flex; flex-direction: column; gap: 10px;
  }
  .ai-side.left { align-items: flex-start; }
  .ai-side.right { align-items: flex-end; }

  .seat-card {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 14px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--line);
    min-width: 170px; transition: border-color .2s, box-shadow .2s;
  }
  .seat-card.acting {
    border-color: rgba(229, 184, 105, 0.7);
    box-shadow: 0 0 0 1px rgba(229, 184, 105, 0.25);
  }
  .avatar {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700;
    background: rgba(255,255,255,.08); color: var(--text); border: 1px solid var(--line);
  }
  .avatar.ll { background: var(--accent-bg); color: var(--accent); border-color: rgba(229,184,105,.5); }
  .seat-meta { display: flex; flex-direction: column; gap: 2px; }
  .seat-name { font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
  .seat-sub { font-size: 11px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
  .count-badge {
    font-size: 16px; font-weight: 700; color: var(--text); margin-left: auto;
    font-variant-numeric: tabular-nums;
  }
  .count-badge.warn { color: #f08a6c; }
  .thinking {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: var(--accent);
  }
  .spinner {
    width: 10px; height: 10px; border-radius: 50%;
    border: 1.5px solid rgba(229,184,105,.25); border-top-color: var(--accent);
    animation: spin .7s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* 桌面出牌区 */
  .center-arena {
    display: grid;
    grid-template-rows: 1fr auto 1fr;
    height: 100%;
    align-items: center;
    justify-items: center;
    position: relative;
  }
  .side-plays {
    width: 100%; display: flex; justify-content: space-between; align-items: center;
    padding: 0 18px; min-height: 92px;
  }
  .play-slot {
    min-height: 82px; display: flex; align-items: center; justify-content: center;
  }
  .play-slot.left { justify-content: flex-start; }
  .play-slot.right { justify-content: flex-end; }
  .pass-pill {
    font-size: 13px; color: var(--muted); padding: 5px 14px; border-radius: 999px;
    background: rgba(255,255,255,.06); border: 1px solid var(--line);
  }
  .bid-pill {
    font-size: 13px; font-weight: 650; color: var(--accent); padding: 5px 14px; border-radius: 999px;
    background: var(--accent-bg); border: 1px solid rgba(229,184,105,.38);
  }

  /* 结算横幅 */
  .result-banner {
    display: none; flex-direction: column; align-items: center; gap: 8px;
    padding: 14px 26px; border-radius: 14px;
    background: rgba(9, 20, 16, 0.92); border: 1px solid rgba(229,184,105,.45);
    box-shadow: 0 14px 40px rgba(0,0,0,.45);
    z-index: 20;
  }
  .result-banner.show { display: flex; }
  .result-title { font-size: 20px; font-weight: 700; letter-spacing: .5px; }
  .result-title.win { color: var(--accent); }
  .result-title.lose { color: #e28479; }
  .result-sub { font-size: 12px; color: var(--muted); }

  /* AI 复盘摊牌区 */
  .reveal-fan { display: flex; flex-wrap: wrap; max-width: 220px; gap: 2px; margin-top: 4px; }

  /* 底部玩家操作区 + 手牌 */
  .bottom-zone {
    display: flex; flex-direction: column; align-items: center;
    padding: 4px 18px 18px; gap: 10px;
  }
  .my-action-bar {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    min-height: 40px;
  }
  .btn {
    border: 1px solid var(--line); background: var(--btn); color: var(--text);
    border-radius: 9px; padding: 8px 20px; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: .15s; min-width: 78px;
  }
  .btn:hover:not(:disabled) { background: var(--btn-hover); transform: translateY(-1px); }
  .btn:disabled { opacity: .35; cursor: not-allowed; }
  .btn.primary {
    background: var(--primary); color: var(--primary-text); border-color: transparent;
  }
  .btn.primary:hover:not(:disabled) { filter: brightness(1.07); }
  .btn.ghost { background: rgba(255,255,255,.06); }

  .my-footer {
    display: flex; align-items: flex-end; justify-content: center; gap: 14px; width: 100%;
  }
  .hand-fan {
    display: flex; align-items: flex-end; justify-content: center;
    padding: 18px 10px 2px; min-height: 132px;
  }

  /* 精致扑克牌 */
  .card {
    position: relative;
    width: 66px; height: 98px;
    background: var(--card); color: var(--ink);
    border: 1px solid var(--card-border);
    border-radius: 8px;
    box-shadow: -2px 4px 10px rgba(0,0,0,.32);
    margin-left: -26px;
    transition: transform .12s ease, box-shadow .12s ease;
    cursor: pointer;
    flex-shrink: 0;
  }
  .card:first-child { margin-left: 0; }
  .card:hover { transform: translateY(-6px); }
  .card.selected {
    transform: translateY(-20px);
    box-shadow: 0 10px 18px rgba(0,0,0,.42), 0 0 0 2px var(--accent);
  }
  .card.red { color: var(--red); }
  .card.joker-b { color: var(--red); background: linear-gradient(160deg, #fffaf0 0%, #f9ebd6 100%); }
  .card.joker-s { color: #1f332c; background: linear-gradient(160deg, #f7faf8 0%, #e5eeea 100%); }
  .card-corner {
    position: absolute; top: 5px; left: 6px;
    display: flex; flex-direction: column; align-items: center; line-height: 1.0;
  }
  .card-rank { font-size: 16px; font-weight: 750; letter-spacing: -.5px; }
  .card-suit { font-size: 13px; margin-top: 1px; }
  .card-center {
    position: absolute; right: 7px; bottom: 6px;
    font-size: 24px; opacity: .88; line-height: 1;
  }
  .card-joker-txt {
    position: absolute; top: 7px; left: 6px;
    writing-mode: vertical-rl; font-size: 12px; font-weight: 800; letter-spacing: 2px;
  }

  /* 桌面出牌小卡 */
  .card.sm {
    width: 48px; height: 70px; margin-left: -20px; cursor: default; border-radius: 6px;
  }
  .card.sm:first-child { margin-left: 0; }
  .card.sm:hover { transform: none; }
  .card.sm .card-rank { font-size: 13px; }
  .card.sm .card-suit { font-size: 10px; }
  .card.sm .card-center { font-size: 17px; right: 5px; bottom: 4px; }
  .card.sm .card-joker-txt { font-size: 10px; top: 5px; left: 4px; letter-spacing: 1px; }

  /* 底牌/摊牌迷你卡 */
  .card.xs {
    width: 32px; height: 44px; margin-left: 0; cursor: default; border-radius: 5px;
    box-shadow: 0 2px 5px rgba(0,0,0,.28);
  }
  .card.xs:hover { transform: none; }
  .card.xs .card-corner { top: 3px; left: 4px; }
  .card.xs .card-rank { font-size: 11px; }
  .card.xs .card-suit { font-size: 9px; }
  .card.xs .card-center { display: none; }
  .card.xs .card-joker-txt { font-size: 9px; top: 3px; left: 4px; letter-spacing: 0; }
  .card.back {
    background: repeating-linear-gradient(135deg, #214539 0 4px, #19362c 4px 8px);
    border-color: rgba(229,184,105,.35);
  }

  .toast {
    position: fixed; top: 62px; left: 50%; transform: translateX(-50%);
    background: rgba(15, 25, 22, 0.94); color: #f6d38b;
    border: 1px solid rgba(229,184,105,.4); border-radius: 8px;
    padding: 7px 14px; font-size: 12px; opacity: 0; pointer-events: none; transition: .2s; z-index: 50;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <span>HyperDou v1.0</span>
      <span class="brand-tag" id="engineBadge">Net 极速</span>
    </div>
    <div class="controls">
      <div class="seg" id="engineSeg">
        <button data-val="net" class="active">Net 纯神经</button>
        <button data-val="max">Max 搜索</button>
      </div>
      <div class="seg" id="modeSeg">
        <button data-val="bid123" class="active">叫分赛</button>
        <button data-val="pure">纯出牌</button>
      </div>
      <select class="mini-sel" id="seatSel" title="选择席位">
        <option value="random">随机席位</option>
        <option value="landlord">坐地主(纯)</option>
        <option value="down">坐下农(纯)</option>
        <option value="up">坐上农(纯)</option>
      </select>
      <button class="btn-top" id="btnToggleCnt">记牌器</button>
      <button class="btn-top" id="btnNew">新开</button>
    </div>
  </header>

  <section class="infobar">
    <div class="bottom-box">
      <span class="bottom-label">底牌</span>
      <div id="bottomCards" style="display:flex;gap:5px;"></div>
    </div>
    <div class="meta-pill">
      <span>底分 <b id="bidVal">-</b></span>
      <span>炸弹 <b id="bombVal">0</b></span>
      <span>倍率 <b id="multVal">1×</b></span>
      <span id="latencyInfo" style="color:var(--muted);"></span>
    </div>
    <div class="counter-strip" id="counterStrip"></div>
  </section>

  <main class="table">
    <!-- 左：上家 AI -->
    <aside class="ai-side left">
      <div class="seat-card" id="leftCard">
        <div class="avatar" id="leftAvatar">AI</div>
        <div class="seat-meta">
          <div class="seat-name">上家 AI <span id="leftRole" style="font-size:11px;color:var(--accent);"></span></div>
          <div class="seat-sub" id="leftSub">等待中</div>
        </div>
        <div class="count-badge" id="leftCount">17</div>
      </div>
      <div class="reveal-fan" id="leftReveal"></div>
    </aside>

    <!-- 中央牌桌 -->
    <div class="center-arena">
      <div class="side-plays">
        <div class="play-slot left" id="leftPlay"></div>
        <div class="play-slot right" id="rightPlay"></div>
      </div>

      <div class="result-banner" id="resultBanner">
        <div class="result-title" id="resultTitle"></div>
        <div class="result-sub" id="resultSub"></div>
        <button class="btn primary" id="btnAgain" style="margin-top:4px;">再来一局</button>
      </div>

      <div class="play-slot" id="myPlay"></div>
    </div>

    <!-- 右：下家 AI -->
    <aside class="ai-side right">
      <div class="seat-card" id="rightCard">
        <div class="avatar" id="rightAvatar">AI</div>
        <div class="seat-meta">
          <div class="seat-name">下家 AI <span id="rightRole" style="font-size:11px;color:var(--accent);"></span></div>
          <div class="seat-sub" id="rightSub">等待中</div>
        </div>
        <div class="count-badge" id="rightCount">17</div>
      </div>
      <div class="reveal-fan" id="rightReveal"></div>
    </aside>
  </main>

  <footer class="bottom-zone">
    <div class="my-action-bar" id="actionBar"></div>
    <div class="my-footer">
      <div class="seat-card" id="meCard" style="min-width:148px;">
        <div class="avatar" id="meAvatar">我</div>
        <div class="seat-meta">
          <div class="seat-name">我 <span id="meRole" style="font-size:11px;color:var(--accent);"></span></div>
          <div class="seat-sub" id="meSub">就绪</div>
        </div>
        <div class="count-badge" id="meCount">17</div>
      </div>
      <div class="hand-fan" id="myHand"></div>
    </div>
  </footer>
</div>
<div class="toast" id="toast"></div>

<script>
const RANK_ORDER = [30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3];
const RANK_TEXT = {30:'大',20:'小',17:'2',14:'A',13:'K',12:'Q',11:'J',10:'10',9:'9',8:'8',7:'7',6:'6',5:'5',4:'4',3:'3'};
const SUIT_SYM = {S:'♠', H:'♥', C:'♣', D:'♦'};
const ROLE_CN = {landlord:'地主', landlord_down:'下农', landlord_up:'上农', '':'待定'};

let state = null;
let selectedIds = new Set();
let legalKeySet = new Set();
let hintCache = { alts: [], idx: 0 };
let busy = false;
let dragging = false;
let dragTargetState = true;
let showCounter = true;
let curEngine = 'net';
let curMode = 'bid123';

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 1800);
}

function keyOfRanks(arr) {
  return [...arr].sort((a,b) => a - b).join(',');
}

function createCardEl(c, sizeClass = '', clickable = false) {
  const div = document.createElement('div');
  const isRed = c.suit === 'H' || c.suit === 'D';
  let cls = 'card ' + sizeClass;
  if (c.rank === 30) cls += ' joker-b';
  else if (c.rank === 20) cls += ' joker-s';
  else if (isRed) cls += ' red';
  if (clickable && selectedIds.has(c.id)) cls += ' selected';
  div.className = cls;
  div.dataset.id = c.id;

  if (c.rank === 30 || c.rank === 20) {
    div.innerHTML = `<div class="card-joker-txt">${c.rank === 30 ? '大王' : '小王'}</div><div class="card-center">★</div>`;
  } else {
    const r = RANK_TEXT[c.rank];
    const s = SUIT_SYM[c.suit] || '';
    div.innerHTML = `<div class="card-corner"><span class="card-rank">${r}</span><span class="card-suit">${s}</span></div><div class="card-center">${s}</div>`;
  }

  if (clickable) {
    div.addEventListener('mousedown', (e) => {
      e.preventDefault();
      dragging = true;
      dragTargetState = !selectedIds.has(c.id);
      toggleCard(c.id, dragTargetState);
    });
    div.addEventListener('mouseenter', () => {
      if (dragging) toggleCard(c.id, dragTargetState);
    });
  }
  return div;
}

window.addEventListener('mouseup', () => { dragging = false; });

function toggleCard(id, forceVal) {
  if (forceVal) selectedIds.add(id);
  else selectedIds.delete(id);
  const el = document.querySelector(`#myHand .card[data-id="${id}"]`);
  if (el) el.classList.toggle('selected', selectedIds.has(id));
  updatePlayBtn();
}

function selectedRanks() {
  if (!state) return [];
  return state.me.cards.filter(c => selectedIds.has(c.id)).map(c => c.rank);
}

function updatePlayBtn() {
  const btn = document.getElementById('btnPlay');
  if (!btn || !state) return;
  const ranks = selectedRanks();
  btn.disabled = busy || ranks.length === 0 || !legalKeySet.has(keyOfRanks(ranks));
}

function renderPlaySlot(elId, last) {
  const el = document.getElementById(elId);
  el.innerHTML = '';
  if (!last) return;
  if (last.type === 'bid') {
    el.innerHTML = `<span class="bid-pill">${last.bid === 0 ? '不叫' : last.bid + ' 分'}</span>`;
  } else if (last.type === 'pass') {
    el.innerHTML = `<span class="pass-pill">不要</span>`;
  } else if (last.type === 'play') {
    last.cards.forEach(c => el.appendChild(createCardEl(c, 'sm', false)));
  }
}

function renderSeat(prefix, info, isOver) {
  const card = document.getElementById(prefix + 'Card');
  const avatar = document.getElementById(prefix + 'Avatar');
  const role = document.getElementById(prefix + 'Role');
  const sub = document.getElementById(prefix + 'Sub');
  const cnt = document.getElementById(prefix + 'Count');
  card.classList.toggle('acting', info.is_acting);
  const isLL = info.role === 'landlord';
  avatar.classList.toggle('ll', isLL);
  avatar.textContent = isLL ? '主' : (prefix === 'me' ? '我' : '农');
  role.textContent = ROLE_CN[info.role] || '';
  cnt.textContent = info.count;
  cnt.classList.toggle('warn', info.count <= 2 && info.count > 0);
  if (isOver) {
    sub.textContent = (info.score >= 0 ? '+' : '') + info.score.toFixed(0) + ' 分';
  } else if (info.is_acting) {
    sub.innerHTML = prefix === 'me'
      ? '<span style="color:var(--accent);">轮到你</span>'
      : '<span class="thinking"><span class="spinner"></span>思考中</span>';
  } else {
    sub.textContent = '等待中';
  }
}

function renderState(s) {
  state = s;
  selectedIds.clear();
  hintCache = { alts: [], idx: 0 };
  legalKeySet = new Set((s.legal_actions || []).map(keyOfRanks));

  document.getElementById('engineBadge').textContent = s.ai_engine === 'max' ? 'Max 搜索' : 'Net 极速';
  document.getElementById('bidVal').textContent = s.highest_bid > 0 ? s.highest_bid : '-';
  document.getElementById('bombVal').textContent = s.bomb_num;
  document.getElementById('multVal').textContent = s.multiplier + '×';
  document.getElementById('latencyInfo').textContent = s.last_ai_ms > 0 ? `${s.last_ai_tag} ${s.last_ai_ms}ms` : '';

  // 底牌
  const botEl = document.getElementById('bottomCards');
  botEl.innerHTML = '';
  if (s.bottom_revealed && s.bottom.length === 3) {
    s.bottom.forEach(c => botEl.appendChild(createCardEl(c, 'xs', false)));
  } else {
    for (let i = 0; i < 3; i++) {
      const bk = document.createElement('div');
      bk.className = 'card xs back';
      botEl.appendChild(bk);
    }
  }

  // 记牌器
  const cntEl = document.getElementById('counterStrip');
  cntEl.style.display = showCounter ? 'flex' : 'none';
  cntEl.innerHTML = '';
  for (const r of RANK_ORDER) {
    const n = s.unseen_counter[String(r)] || 0;
    const cell = document.createElement('div');
    cell.className = 'cnt-cell';
    cell.innerHTML = `<span class="cnt-r">${RANK_TEXT[r]}</span><span class="cnt-n ${n === 0 ? 'zero' : (n === 4 || r >= 20 ? 'hot' : '')}">${n}</span>`;
    cntEl.appendChild(cell);
  }

  renderSeat('left', s.left, s.is_over);
  renderSeat('right', s.right, s.is_over);
  renderSeat('me', s.me, s.is_over);

  renderPlaySlot('leftPlay', s.left.last);
  renderPlaySlot('rightPlay', s.right.last);
  renderPlaySlot('myPlay', s.me.last);

  // 摊牌复盘
  ['left', 'right'].forEach(side => {
    const rev = document.getElementById(side + 'Reveal');
    rev.innerHTML = '';
    if (s.is_over && s[side].cards.length) {
      s[side].cards.forEach(c => rev.appendChild(createCardEl(c, 'xs', false)));
    }
  });

  // 我的手牌
  const handEl = document.getElementById('myHand');
  handEl.innerHTML = '';
  s.me.cards.forEach(c => handEl.appendChild(createCardEl(c, '', !s.is_over && s.phase === 'playing')));

  // 操作按钮栏
  const bar = document.getElementById('actionBar');
  bar.innerHTML = '';
  if (!s.is_over && s.is_human_turn) {
    if (s.phase === 'bidding') {
      const legalBids = new Set(s.legal_actions.map(a => a[0]));
      [0, 1, 2, 3].forEach(b => {
        if (!legalBids.has(b)) return;
        const btn = document.createElement('button');
        btn.className = b === 0 ? 'btn ghost' : 'btn primary';
        btn.textContent = b === 0 ? '不叫' : b + ' 分';
        btn.onclick = () => sendHumanAction([b]);
        bar.appendChild(btn);
      });
      const hBtn = document.createElement('button');
      hBtn.className = 'btn';
      hBtn.textContent = '提示';
      hBtn.onclick = requestHint;
      bar.appendChild(hBtn);
    } else {
      if (s.can_pass) {
        const pBtn = document.createElement('button');
        pBtn.className = 'btn ghost';
        pBtn.textContent = '不要';
        pBtn.onclick = () => sendHumanAction([]);
        bar.appendChild(pBtn);
      }
      const cBtn = document.createElement('button');
      cBtn.className = 'btn ghost';
      cBtn.textContent = '重选';
      cBtn.onclick = () => {
        selectedIds.clear();
        document.querySelectorAll('#myHand .card.selected').forEach(el => el.classList.remove('selected'));
        updatePlayBtn();
      };
      bar.appendChild(cBtn);

      const hBtn = document.createElement('button');
      hBtn.className = 'btn';
      hBtn.textContent = '提示';
      hBtn.onclick = requestHint;
      bar.appendChild(hBtn);

      const playBtn = document.createElement('button');
      playBtn.id = 'btnPlay';
      playBtn.className = 'btn primary';
      playBtn.textContent = '出牌';
      playBtn.disabled = true;
      playBtn.onclick = () => {
        const ids = [...selectedIds];
        const ranks = selectedRanks();
        sendHumanAction(ranks, ids);
      };
      bar.appendChild(playBtn);
    }
  }

  // 结算横幅
  const banner = document.getElementById('resultBanner');
  if (s.is_over) {
    banner.classList.add('show');
    const title = document.getElementById('resultTitle');
    const sub = document.getElementById('resultSub');
    if (s.is_draw) {
      title.className = 'result-title';
      title.textContent = '三家不叫 · 流局';
      sub.textContent = '无人叫分，本局 0 分';
    } else {
      const iWon = (s.winner === 'landlord' && s.me.role === 'landlord') || (s.winner === 'farmer' && s.me.role !== 'landlord');
      title.className = 'result-title ' + (iWon ? 'win' : 'lose');
      title.textContent = iWon ? '胜利' : '惜败';
      const spr = s.spring ? ' · 春天/反春' : '';
      sub.textContent = `${s.winner === 'landlord' ? '地主胜' : '农民胜'} · 炸弹 ${s.bomb_num} · 倍率 ${s.multiplier}×${spr} · 本局得分 ${s.me.score >= 0 ? '+' : ''}${s.me.score.toFixed(0)}`;
    }
  } else {
    banner.classList.remove('show');
  }

  // 轮到 AI 时自动逐手推进（带自然节奏）
  if (!s.is_over && !s.is_human_turn) {
    setTimeout(stepAI, 420);
  }
}

async function api(url, body = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || '请求失败');
  return data;
}

async function startNew() {
  if (busy) return;
  busy = true;
  try {
    const seat = document.getElementById('seatSel').value;
    const s = await api('/api/new_game', { mode: curMode, ai_engine: curEngine, seat_pref: seat });
    renderState(s);
  } catch (e) { showToast(e.message); }
  finally { busy = false; }
}

async function sendHumanAction(ranks, cardIds = null) {
  if (busy) return;
  busy = true;
  try {
    const s = await api('/api/play', { ranks, card_ids: cardIds });
    renderState(s);
  } catch (e) { showToast(e.message); }
  finally { busy = false; updatePlayBtn(); }
}

async function stepAI() {
  if (busy || !state || state.is_over || state.is_human_turn) return;
  busy = true;
  try {
    const s = await api('/api/ai_step');
    busy = false;
    renderState(s);
  } catch (e) {
    busy = false;
    showToast(e.message);
  }
}

async function requestHint() {
  if (!state || !state.is_human_turn) return;
  try {
    if (!hintCache.alts.length) {
      const h = await api('/api/hint');
      hintCache = { alts: h.alternatives || [], idx: 0 };
    }
    if (!hintCache.alts.length) return;
    const mv = hintCache.alts[hintCache.idx % hintCache.alts.length];
    hintCache.idx += 1;
    if (state.phase === 'bidding') {
      showToast('HyperDou 推荐：' + (mv[0] === 0 ? '不叫' : mv[0] + ' 分'));
      return;
    }
    if (!mv.length) {
      selectedIds.clear();
      document.querySelectorAll('#myHand .card.selected').forEach(el => el.classList.remove('selected'));
      updatePlayBtn();
      showToast('HyperDou 推荐：不要');
      return;
    }
    // 选中对应点数手牌
    const need = {};
    mv.forEach(r => need[r] = (need[r] || 0) + 1);
    selectedIds.clear();
    // 从小到大优先选（更符合人类出牌直觉）
    const handRev = [...state.me.cards].reverse();
    for (const c of handRev) {
      if (need[c.rank] > 0) {
        selectedIds.add(c.id);
        need[c.rank] -= 1;
      }
    }
    document.querySelectorAll('#myHand .card').forEach(el => {
      el.classList.toggle('selected', selectedIds.has(Number(el.dataset.id)));
    });
    updatePlayBtn();
  } catch (e) { showToast(e.message); }
}

// 顶栏交互绑定
document.querySelectorAll('#engineSeg button').forEach(b => {
  b.onclick = () => {
    curEngine = b.dataset.val;
    document.querySelectorAll('#engineSeg button').forEach(x => x.classList.toggle('active', x === b));
    startNew();
  };
});
document.querySelectorAll('#modeSeg button').forEach(b => {
  b.onclick = () => {
    curMode = b.dataset.val;
    document.querySelectorAll('#modeSeg button').forEach(x => x.classList.toggle('active', x === b));
    startNew();
  };
});
document.getElementById('seatSel').onchange = () => {
  const v = document.getElementById('seatSel').value;
  if (v !== 'random' && curMode !== 'pure') {
    curMode = 'pure';
    document.querySelectorAll('#modeSeg button').forEach(x => x.classList.toggle('active', x.dataset.val === 'pure'));
  }
  startNew();
};
document.getElementById('btnNew').onclick = startNew;
document.getElementById('btnAgain').onclick = startNew;
document.getElementById('btnToggleCnt').onclick = () => {
  showCounter = !showCounter;
  document.getElementById('counterStrip').style.display = showCounter ? 'flex' : 'none';
};

// 初始化加载当前局面
fetch('/api/state').then(r => r.json()).then(renderState);
</script>
</body>
</html>
"""


class NewGameReq(BaseModel):
    mode: str = "bid123"
    ai_engine: str = "net"
    seat_pref: str = "random"


class PlayReq(BaseModel):
    ranks: List[int]
    card_ids: Optional[List[int]] = None


def create_app(device: torch.device) -> FastAPI:
    app = FastAPI(title="HyperDou v1.0 Web UI")
    session = GameSession(device=device)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PAGE

    @app.get("/api/state")
    def get_state():
        with session.lock:
            return session._snapshot_unlocked()

    @app.post("/api/new_game")
    def new_game(req: NewGameReq):
        return session.new_game(mode=req.mode, ai_engine=req.ai_engine, seat_pref=req.seat_pref)

    @app.post("/api/play")
    def play(req: PlayReq):
        return session.human_action(ranks=req.ranks, card_ids=req.card_ids)

    @app.post("/api/ai_step")
    def ai_step():
        return session.ai_step()

    @app.post("/api/hint")
    def hint():
        return session.get_hint()

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--gpu", action="store_true", help="Use CUDA GPU (default CPU ~7ms/move, zero GPU contention)")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.gpu and torch.cuda.is_available()) else "cpu")
    print(f"[HyperDou WebUI] Starting on http://{args.host}:{args.port} (device={device})", flush=True)
    app = create_app(device=device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
