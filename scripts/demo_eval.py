"""Quick self-play demo & latency check for HyperDou-Net."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperdou.player import HyperDouNetPlayer

FULL_DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Local checkpoint path (defaults to HF download)")
    ap.add_argument("--mode", type=str, default="bid123", choices=["pure", "bid123", "full"])
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    player = HyperDouNetPlayer(args.ckpt) if args.ckpt else HyperDouNetPlayer.from_pretrained()
    rng = random.Random(args.seed)
    deck = list(FULL_DECK)
    rng.shuffle(deck)
    first, second, third, bottom = sorted(deck[:17]), sorted(deck[17:34]), sorted(deck[34:51]), sorted(deck[51:54])

    player.reset(first, second, third, bottom, mode=args.mode)
    steps = 0
    t0 = time.perf_counter()
    while not player.env.done:
        mv = player.act()
        steps += 1
        if steps <= 6:
            print(f"  step {steps:2d}: action={mv}")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[Demo Done] mode={args.mode} | steps={steps} | total={dt_ms:.1f}ms "
        f"({dt_ms/max(1,steps):.2f} ms/move) | landlord_won={player.env.landlord_won} "
        f"| scores={list(player.env.seat_scores)}"
    )


if __name__ == "__main__":
    main()
