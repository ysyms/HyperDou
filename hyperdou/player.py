"""Minimal zero-leak inference wrapper for HyperDou-Net (pure neural, zero search)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import doudizhu_rs
import numpy as np
import torch

from hyperdou.ftt_model import FTTActorV6


class HyperDouNetPlayer:
    """Zero-leak 3-seat isolated player supporting pure play and 0/1/2/3 bidding."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: Optional[str | torch.device] = None,
        ckpt_key: str = "eval_ema",
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ck = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.iter = int(ck.get("iter", 0))
        cfg = ck.get("actor_cfg", {})
        sd = ck[ckpt_key] if ckpt_key in ck else ck.get("eval_ema", ck.get("actor", ck))
        self.actor = FTTActorV6(**cfg).to(self.device).eval()
        self.actor.load_state_dict(sd, strict=True)
        self.env = doudizhu_rs.FttSingleEnvV6()
        self.caches_by_seat = None

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "ysyms/HyperDou",
        filename: str = "hyperdou_net_v0.5_it10500_bf16.pt",
        device: Optional[str | torch.device] = None,
    ) -> "HyperDouNetPlayer":
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        return cls(local_path, device=device)

    def _init_caches(self) -> None:
        # Physically isolated KV caches for seats 0/1/2 (zero cross-seat leakage).
        self.caches_by_seat = [
            self.actor.init_kv_caches(1, device=self.device, dtype=torch.float32, use_fp8=False)
            for _ in range(3)
        ]

    def reset(
        self,
        first: Sequence[int],
        second: Sequence[int],
        third: Sequence[int],
        bottom: Sequence[int],
        mode: str = "pure",
    ) -> None:
        """Reset deal with AlphaDou card encoding (3..14, 17=2, 20=SJ, 30=BJ).

        mode: "pure" (seat 0 fixed landlord) | "bid123" (0/1/2/3 bidding) | "full" (bidding+doubling).
        """
        self.env.reset_with_cards(list(first), list(second), list(third), list(bottom), mode=mode)
        self._init_caches()

    def sync_external_action(self, action: Sequence[int]) -> None:
        """Advance opponent/teammate action without running forward on their private hand."""
        if self.env.done:
            return
        for mid in self.env.encode_external_macro([int(c) for c in action]):
            for s in range(3):
                FTTActorV6.advance_caches_empty(self.caches_by_seat[s], steps=1)
            self.env.step_micro(int(mid))

    @torch.inference_mode()
    def act(self, return_first_logits: bool = False):
        """Run greedy macro-action for the currently acting seat and step the internal env."""
        first_logits = None
        while not self.env.done:
            a, lg = self._step_micro_greedy()
            if first_logits is None:
                first_logits = lg
            committed, _done, move_cards = self.env.step_micro(a)
            if committed:
                res = [int(c) for c in move_cards]
                return (res, first_logits) if return_first_logits else res
        return ([], first_logits) if return_first_logits else []

    @torch.inference_mode()
    def _step_micro_greedy(self):
        obs_b, glob_b, mask_b, ep_id, _role, _seat = self.env.observe()
        obs_t = torch.from_numpy(np.frombuffer(obs_b, dtype=np.uint8).reshape(1, 15, 8).copy()).to(self.device)
        glob_t = torch.from_numpy(np.frombuffer(glob_b, dtype=np.uint8).reshape(1, 30).copy()).to(self.device)
        mask_t = torch.from_numpy(np.frombuffer(mask_b, dtype=np.uint8).reshape(1, 134).copy()).bool().to(self.device)
        ep_t = torch.tensor([int(ep_id)], dtype=torch.long, device=self.device)
        seat = int(glob_t[0, 4].item())

        logits = self.actor.forward_step(obs_t, glob_t, self.caches_by_seat[seat], ep_t, legal_mask=mask_t)
        for s_other in range(3):
            if s_other != seat:
                FTTActorV6.advance_caches_empty(self.caches_by_seat[s_other], steps=1)

        lg_masked = logits.float().masked_fill(~mask_t, -1e9)[0]
        a = int(lg_masked.argmax(dim=-1).item())
        return a, lg_masked.detach().cpu()
