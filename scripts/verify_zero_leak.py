"""Gate 00 Bit-Exact Zero-Leak Verification for HyperDou-Net and HyperDou-Max.

Runs three strict audits:
  1. Step-1 Pure-Play hidden-card swap across opponents;
  2. Bidding-phase hidden-hands + hidden-bottom-cards swap (Gate 00E);
  3. Full Midgame Every-Step Hidden-Card Reshuffle Audit (inspired by independent third-party
     audits): plays N full self-play games (~500+ midgame decision points across all 3 seats),
     reshuffles ALL remaining hidden opponent/teammate cards consistent with public played
     history & card counts at EVERY step, replays the identical public move history from turn 0,
     and asserts Max |logits diff| == 0.00000000 and 0 action differences!
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperdou.player import HyperDouNetPlayer
from hyperdou.max_player import HyperDouMaxPlayer

FULL_DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


def _subtract_cards(hand: List[int], move: List[int]) -> List[int]:
    c = Counter(hand)
    for x in move:
        c[x] -= 1
    out = []
    for k, v in sorted(c.items()):
        out.extend([k] * v)
    return out


def verify_step1_and_bidding(player, trials: int = 10, label: str = "HyperDou-Net") -> None:
    rng = random.Random(2026)

    # 1) Pure play: swap unknown 34 cards between Seat 1 & Seat 2 while keeping Seat 0 identical
    max_play_diff = 0.0
    for t in range(trials):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        f, s, th, b = sorted(deck[:17]), sorted(deck[17:34]), sorted(deck[34:51]), sorted(deck[51:54])
        rem = list(s) + list(th)
        rng.shuffle(rem)
        s2, th2 = sorted(rem[:17]), sorted(rem[17:])

        player.reset(f, s, th, b, mode="pure")
        _, lg1 = player.act(return_first_logits=True)

        player.reset(f, s2, th2, b, mode="pure")
        _, lg2 = player.act(return_first_logits=True)

        diff = float((lg1 - lg2).abs().max().item())
        max_play_diff = max(max_play_diff, diff)
        assert diff == 0.0, f"[{label}] Play leak detected on trial {t}: {diff}"

    # 2) Bidding phase: swap opponents' hands AND hidden 3 bottom cards
    max_bid_diff = 0.0
    for t in range(trials):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        hero = sorted(deck[17:34])
        pool = list(deck[:17]) + list(deck[34:54])

        rng.shuffle(pool)
        f1, th1, b1 = sorted(pool[:17]), sorted(pool[17:34]), sorted(pool[34:37])
        rng.shuffle(pool)
        f2, th2, b2 = sorted(pool[:17]), sorted(pool[17:34]), sorted(pool[34:37])

        player.reset(f1, hero, th1, b1, mode="bid123")
        player.sync_external_action([1])
        a1, lg1 = player.act(return_first_logits=True)

        player.reset(f2, hero, th2, b2, mode="bid123")
        player.sync_external_action([1])
        a2, lg2 = player.act(return_first_logits=True)

        diff = float((lg1 - lg2).abs().max().item())
        max_bid_diff = max(max_bid_diff, diff)
        assert diff == 0.0 and a1 == a2, f"[{label}] Bidding leak detected on trial {t}: diff={diff}, {a1} vs {a2}"

    print(f"[Gate 00 PASS | {label}] Step-1 Pure-Play swap ({trials} trials): Max |diff| = {max_play_diff:.8f}")
    print(f"[Gate 00 PASS | {label}] Bidding hidden hands+bottom swap ({trials} trials): Max |diff| = {max_bid_diff:.8f}")


def verify_full_midgame_every_step(player: HyperDouNetPlayer, num_games: int = 20) -> Tuple[int, float, int]:
    """Every-decision-point midgame reshuffle audit across num_games full games (~500+ points)."""
    rng = random.Random(20261211)
    total_points = 0
    max_diff = 0.0
    action_diffs = 0

    for g_idx in range(num_games):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        f0, s0, t0, b0 = sorted(deck[:17]), sorted(deck[17:34]), sorted(deck[34:51]), sorted(deck[51:54])

        # Record a full real game (seat 0 = Landlord with f0+b0, seat 1 = s0, seat 2 = t0)
        cur_hands = [sorted(f0 + b0), list(s0), list(t0)]
        played_by_seat: List[List[int]] = [[], [], []]
        history: List[Tuple[int, List[int]]] = []

        player.reset(f0, s0, t0, b0, mode="pure")
        while not player.env.done:
            _, glob_b, _, _, _, _ = player.env.observe()
            seat = int(glob_b[4])
            # Record decision point & test counterfactual reshuffle of the OTHER TWO seats' remaining cards!
            if len(history) >= 1:
                other = [x for x in (0, 1, 2) if x != seat]
                rem_a, rem_b = cur_hands[other[0]], cur_hands[other[1]]
                if rem_a and rem_b:
                    # Reshuffle remaining unseen cards between the other two seats, preserving exact
                    # played history and revealed bottom cards b0 (Seat 0's initial 20 = f_alt + b0)!
                    pool = list(rem_a) + list(rem_b)
                    # If seat != 0, seat 0 is in `other` and its initial hand must contain bottom b0.
                    # Remaining bottom cards still held by seat 0 stay in seat 0; reshuffle all non-bottom unseen cards.
                    ok_alt = False
                    for _ in range(16):
                        if seat == 0:
                            rng.shuffle(pool)
                            alt_rem_a = pool[: len(rem_a)]
                            alt_rem_b = pool[len(rem_a) :]
                            alt_init = {
                                0: list(f0),
                                1: sorted(played_by_seat[1] + alt_rem_a),
                                2: sorted(played_by_seat[2] + alt_rem_b),
                            }
                            ok_alt = (len(alt_init[1]) == 17 and len(alt_init[2]) == 17)
                        else:
                            # Seat 0 is other[0]; ensure remaining bottom cards in seat 0 remain in seat 0
                            ll_c = Counter(rem_a)
                            req_bot = []
                            for bc in b0:
                                if ll_c[bc] > 0:
                                    req_bot.append(bc)
                                    ll_c[bc] -= 1
                            free_pool = list(ll_c.elements()) + list(rem_b)
                            rng.shuffle(free_pool)
                            need_ll = len(rem_a) - len(req_bot)
                            alt_rem_ll = sorted(req_bot + free_pool[:need_ll])
                            alt_rem_fm = sorted(free_pool[need_ll:])
                            ll_full20 = Counter(played_by_seat[0] + alt_rem_ll)
                            if all(ll_full20[bc] >= cnt for bc, cnt in Counter(b0).items()):
                                for bc in b0:
                                    ll_full20[bc] -= 1
                                alt_init = {
                                    0: sorted(ll_full20.elements()),
                                    seat: list(s0 if seat == 1 else t0),
                                    other[1]: sorted(played_by_seat[other[1]] + alt_rem_fm),
                                }
                                ok_alt = (len(alt_init[0]) == 17 and len(alt_init[other[1]]) == 17)
                        if ok_alt:
                            break

                    if ok_alt:
                        # Replay original world & counterfactual world cleanly from turn 0 using sync_external_action for non-Hero seats!
                        def _eval_world(h_f, h_s, h_t):
                            player.reset(h_f, h_s, h_t, b0, mode="pure")
                            for h_seat, h_mv in history:
                                if h_seat == seat:
                                    # Advance hero's own cache with exact same moves
                                    for mid in player.env.encode_external_macro(h_mv):
                                        player._step_micro_greedy()
                                        player.env.step_micro(int(mid))
                                else:
                                    player.sync_external_action(h_mv)
                            return player.act(return_first_logits=True)

                        a_orig, lg_orig = _eval_world(f0, s0, t0)
                        a_alt, lg_alt = _eval_world(alt_init[0], alt_init[1], alt_init[2])
                        diff = float((lg_orig - lg_alt).abs().max().item())
                        max_diff = max(max_diff, diff)
                        if a_orig != a_alt:
                            action_diffs += 1
                        total_points += 1
                        assert diff == 0.0 and a_orig == a_alt, (
                            f"Midgame LEAK at game={g_idx} step={len(history)} seat={seat}: diff={diff}"
                        )

                        # Restore live game state to continue recording
                        player.reset(f0, s0, t0, b0, mode="pure")
                        for _, h_mv in history:
                            player.sync_external_action(h_mv)

            mv = player.act()
            history.append((seat, mv))
            if mv:
                cur_hands[seat] = _subtract_cards(cur_hands[seat], mv)
                played_by_seat[seat].extend(mv)

    print(
        f"[Gate 00 FULL MIDGAME PASS] {num_games} full games, {total_points} midgame decision points across all 3 seats: "
        f"Max |logits diff| = {max_diff:.8f}, action diffs = {action_diffs}"
    )
    return total_points, max_diff, action_diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Local HyperDou-Net checkpoint path")
    ap.add_argument("--yomi-ckpt", type=str, default=None, help="Local Yomi-FTT checkpoint path (for --max)")
    ap.add_argument("--sv-ckpt", type=str, default=None, help="Local SearchValue checkpoint path (for --max)")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--midgame-games", type=int, default=20)
    ap.add_argument("--max", action="store_true", help="Also verify HyperDou-Max (Auction-CFR+ & PuB-MMD-DLS)")
    args = ap.parse_args()

    net_player = HyperDouNetPlayer(args.ckpt) if args.ckpt else HyperDouNetPlayer.from_pretrained()
    verify_step1_and_bidding(net_player, trials=args.trials, label="HyperDou-Net")
    verify_full_midgame_every_step(net_player, num_games=args.midgame_games)

    if args.max:
        max_player = (
            HyperDouMaxPlayer(args.ckpt, yomi_ckpt=args.yomi_ckpt, search_value_ckpt=args.sv_ckpt)
            if args.ckpt
            else HyperDouMaxPlayer.from_pretrained()
        )
        verify_step1_and_bidding(max_player, trials=min(6, args.trials), label="HyperDou-Max")


if __name__ == "__main__":
    main()
