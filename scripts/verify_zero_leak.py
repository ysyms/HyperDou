"""Gate 00 Bit-Exact Zero-Leak Verification for HyperDou-Net.

Verifies that shuffling opponents' hidden cards (and hidden bottom cards during bidding)
produces EXACTLY 0.00000000 difference in Hero's output logits.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperdou.player import HyperDouNetPlayer

FULL_DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


def verify_zero_leak(player: HyperDouNetPlayer, trials: int = 10) -> None:
    rng = random.Random(2026)

    # 1) Pure play: Landlord / Down-Farmer / Up-Farmer opponent hand swap
    max_play_diff = 0.0
    for t in range(trials):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        f, s, th, b = sorted(deck[:17]), sorted(deck[17:34]), sorted(deck[34:51]), sorted(deck[51:54])

        # Swap unknown 34 cards between Seat 1 & Seat 2 while keeping Seat 0 (Landlord) identical
        rem = list(s) + list(th)
        rng.shuffle(rem)
        s2, th2 = sorted(rem[:17]), sorted(rem[17:])

        player.reset(f, s, th, b, mode="pure")
        _, lg1 = player.act(return_first_logits=True)

        player.reset(f, s2, th2, b, mode="pure")
        _, lg2 = player.act(return_first_logits=True)

        diff = float((lg1 - lg2).abs().max().item())
        max_play_diff = max(max_play_diff, diff)
        assert diff == 0.0, f"Play leak detected on trial {t}: {diff}"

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
        _, lg1 = player.act(return_first_logits=True)

        player.reset(f2, hero, th2, b2, mode="bid123")
        player.sync_external_action([1])
        _, lg2 = player.act(return_first_logits=True)

        diff = float((lg1 - lg2).abs().max().item())
        max_bid_diff = max(max_bid_diff, diff)
        assert diff == 0.0, f"Bidding leak detected on trial {t}: {diff}"

    print(f"[Gate 00 PASS] Pure-Play opponent hand swap ({trials} trials): Max |logits diff| = {max_play_diff:.8f}")
    print(f"[Gate 00 PASS] Bidding hidden hands + bottom swap ({trials} trials): Max |logits diff| = {max_bid_diff:.8f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Local checkpoint path (defaults to HF download)")
    ap.add_argument("--trials", type=int, default=10)
    args = ap.parse_args()

    player = (
        HyperDouNetPlayer(args.ckpt)
        if args.ckpt
        else HyperDouNetPlayer.from_pretrained()
    )
    verify_zero_leak(player, trials=args.trials)


if __name__ == "__main__":
    main()
