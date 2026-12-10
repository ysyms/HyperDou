"""Quick self-play demo & honest batch=1 latency check for HyperDou-Net and HyperDou-Max."""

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
from hyperdou.max_player import HyperDouMaxPlayer

FULL_DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Local HyperDou-Net checkpoint path (defaults to HF)")
    ap.add_argument("--yomi-ckpt", type=str, default=None, help="Local Yomi-FTT checkpoint path (for --max)")
    ap.add_argument("--sv-ckpt", type=str, default=None, help="Local SearchValue checkpoint path (for --max)")
    ap.add_argument("--max", action="store_true", help="Run HyperDou-Max search system instead of pure HyperDou-Net")
    ap.add_argument("--objective", type=str, default="adp", choices=["adp", "wp"])
    ap.add_argument("--mode", type=str, default="bid123", choices=["pure", "bid123", "full"])
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = "cpu" if args.cpu else None
    if args.max:
        player = (
            HyperDouMaxPlayer(
                args.ckpt, yomi_ckpt=args.yomi_ckpt, search_value_ckpt=args.sv_ckpt, device=dev, objective=args.objective
            )
            if args.ckpt
            else HyperDouMaxPlayer.from_pretrained(device=dev, objective=args.objective)
        )
        name = f"HyperDou-Max({args.objective.upper()})"
    else:
        player = HyperDouNetPlayer(args.ckpt, device=dev) if args.ckpt else HyperDouNetPlayer.from_pretrained(device=dev)
        name = "HyperDou-Net"

    rng = random.Random(args.seed)
    total_steps = 0
    t0 = time.perf_counter()
    for g in range(args.games):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        first, second, third, bottom = sorted(deck[:17]), sorted(deck[17:34]), sorted(deck[34:51]), sorted(deck[51:54])
        player.reset(first, second, third, bottom, mode=args.mode)
        g_steps = 0
        while not player.env.done:
            mv = player.act()
            g_steps += 1
            if g == 0 and g_steps <= 6:
                print(f"  step {g_steps:2d}: action={mv}")
        total_steps += g_steps
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[{name} Demo Done] mode={args.mode} | device={player.device} | games={args.games} | "
        f"steps={total_steps} | avg={dt_ms/max(1,total_steps):.2f} ms/move | last_scores={list(player.env.seat_scores)}"
    )
    if args.max:
        print(f"  [Search Stats] {player.stats}")


if __name__ == "__main__":
    main()
