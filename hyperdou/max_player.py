"""Zero-leak inference wrapper for HyperDou-Max (HyperDou-Net + Yomi-FTT + V_psi/V_open + PuB-MMD-DLS + Rust 80MB L3 Endgame + Auction-CFR+)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from hyperdou.ftt_model import FTTActorV6, NUM_FSM_ACTIONS
from hyperdou.pub_mmd_dls import PubMmdDlsAdapter


class HyperDouMaxPlayer:
    """Full HyperDou-Max v1.0 AI supporting ADP / WP objectives, pure play, and 0/1/2/3 bidding."""

    def __init__(
        self,
        actor_ckpt: str | Path,
        yomi_ckpt: Optional[str | Path] = None,
        search_value_ckpt: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        objective: str = "adp",
        score_mode: str = "exponential",
        endgame_cards: int = 24,
        beta_ep: float = 0.5,
        use_auction_cfr: bool = False,
        bid_tau: float = 1.20,
        enable_midgame_dag: bool = True,
        farmer_search_mode: str = "strict_eg16",
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.objective = str(objective).lower()
        self.use_auction_cfr = bool(use_auction_cfr)
        self.bid_tau = float(bid_tau)
        self.mode = "pure"
        self.bid_prefix: List[int] = []

        self.adapter = PubMmdDlsAdapter(
            v6_ckpt_path=Path(actor_ckpt),
            yomi_ckpt_path=Path(yomi_ckpt) if yomi_ckpt is not None else None,
            device=self.device,
            v6_key="eval_ema",
            critic_ckpt_path=None,
            search_value_ckpt_path=Path(search_value_ckpt) if search_value_ckpt is not None else None,
            endgame_cards=endgame_cards,
            beta_ep=beta_ep,
            score_mode=score_mode,
            objective=self.objective,
            use_antifusion_eg=(self.objective != "wp"),
            # In WP mode, keep exact Rust win/loss endgame only (avoid ADP-trained midgame DAG noise)
            enable_midgame_dag=(enable_midgame_dag and self.objective != "wp"),
            farmer_search_mode=farmer_search_mode,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "ysyms/HyperDou",
        actor_filename: str = "hyperdou_net_v1.0_bf16.pt",
        yomi_filename: str = "yomi_ftt_v1.0.pt",
        search_value_filename: str = "search_value_v1.0.pt",
        device: Optional[str | torch.device] = None,
        objective: str = "adp",
        **kwargs,
    ) -> "HyperDouMaxPlayer":
        from huggingface_hub import hf_hub_download

        actor_p = hf_hub_download(repo_id=repo_id, filename=actor_filename)
        yomi_p = hf_hub_download(repo_id=repo_id, filename=yomi_filename)
        sv_p = hf_hub_download(repo_id=repo_id, filename=search_value_filename)
        return cls(
            actor_ckpt=actor_p,
            yomi_ckpt=yomi_p,
            search_value_ckpt=sv_p,
            device=device,
            objective=objective,
            **kwargs,
        )

    @property
    def env(self):
        return self.adapter.ftt_env

    @property
    def stats(self):
        return self.adapter.stats

    def reset(
        self,
        first: Sequence[int],
        second: Sequence[int],
        third: Sequence[int],
        bottom: Sequence[int],
        mode: str = "pure",
    ) -> None:
        self.mode = str(mode)
        self.bid_prefix = []
        if self.mode == "pure":
            self.adapter.score_mode = "exponential"
            self.adapter.reset_pure_play(list(first), list(second), list(third), list(bottom))
        else:
            self.adapter.score_mode = "alphadou" if self.mode == "bid123" else "exponential"
            self.adapter.ftt_env.reset_with_cards(list(first), list(second), list(third), list(bottom), mode=self.mode)
            self.adapter.rs_env.reset_with_cards(list(first), list(second), list(third), list(bottom))
            self.adapter.caches_by_seat = [
                self.adapter.actor.init_kv_caches(1, device=self.device, dtype=torch.float32, use_fp8=False)
                for _ in range(3)
            ]
            self.adapter.calibrator.reset_episode()
            self.adapter._just_acted = None

    def sync_external_action(self, action: Sequence[int]) -> None:
        if self.adapter.ftt_env.done:
            return
        _, glob_b, _, _, _, _ = self.adapter.ftt_env.observe()
        phase = int(np.frombuffer(glob_b, dtype=np.uint8)[1])
        act = [int(c) for c in action]
        if phase == 0 and act:
            self.bid_prefix.append(act[0])
        self.adapter.sync_move(act)

    @torch.inference_mode()
    def act(self, return_first_logits: bool = False):
        if self.adapter.ftt_env.done:
            return ([], None) if return_first_logits else []
        obs_b, glob_b, mask_b, ep_id, _role, _seat = self.adapter.ftt_env.observe()
        obs_np = np.frombuffer(obs_b, dtype=np.uint8).reshape(1, 15, 8).copy()
        glob_np = np.frombuffer(glob_b, dtype=np.uint8).reshape(1, 30).copy()
        phase = int(glob_np[0, 1])

        # Play phase: full HyperDou-Max search (PuB-MMD-DLS + Rust 80MB L3 exact endgame)
        if phase in (2, 3):
            first_lg = None
            if return_first_logits:
                lm = [[int(c) for c in m] for m in self.adapter.rs_env.legal_actions()]
                bp_p, _, _, _ = self.adapter._score_legal_macros(lm)
                first_lg = torch.from_numpy(bp_p)
            mv = self.adapter.observe_and_act()
            return (mv, first_lg) if return_first_logits else mv

        # Bidding / Doubling phase: zero-leak FTTActorV6 + optional One-Pass 6-Ply Auction-CFR+
        mask_np = np.frombuffer(mask_b, dtype=np.uint8).reshape(1, NUM_FSM_ACTIONS).copy()
        obs_t = torch.from_numpy(obs_np).to(self.device)
        glob_t = torch.from_numpy(glob_np).to(self.device)
        mask_t = torch.from_numpy(mask_np).bool().to(self.device)
        ep_t = torch.tensor([int(ep_id)], dtype=torch.long, device=self.device)
        seat = int(glob_np[0, 4])

        lg = self.adapter.actor.forward_step(obs_t, glob_t, self.adapter.caches_by_seat[seat], ep_t, legal_mask=mask_t)
        for s in range(3):
            if s != seat:
                FTTActorV6.advance_caches_empty(self.adapter.caches_by_seat[s], steps=1)
        lg_m = lg.float().masked_fill(~mask_t, -1e9)[0]
        aid = int(lg_m.argmax().item())

        if phase == 0 and self.use_auction_cfr and self.adapter.open_value is not None:
            pref = tuple(self.bid_prefix)
            auc = self.adapter.solve_auction_with_v_open(
                my_hand_15=obs_np[0, :, 0],
                hero_seat=seat,
                bid_prefix=pref,
                num_particles=256,
                enable_double=(self.mode == "full"),
                score_mode=self.adapter.score_mode,
            )
            acts = auc["bid_actions"][pref]
            q_vec = auc["bid_q_values"][pref].to(self.device)
            aids = [125 + int(b) for b in acts]
            bp_sub = F.softmax(lg_m[aids], dim=0)
            v_bp = (bp_sub * q_vec).sum()
            pikl = torch.log(bp_sub.clamp(min=1e-6)) + (q_vec - v_bp) / max(0.05, self.bid_tau)
            lg_comb = torch.full_like(lg_m, -1e9)
            for k_i, a_id in enumerate(aids):
                lg_comb[a_id] = pikl[k_i]
            aid = int(lg_comb.argmax().item())
            lg_m = lg_comb

        _, _, mv = self.adapter.ftt_env.step_micro(aid)
        act = [int(c) for c in mv]
        if phase == 0 and act:
            self.bid_prefix.append(act[0])
        self.adapter.rs_env.step(act)
        self.adapter._just_acted = act
        return (act, lg_m.detach().cpu()) if return_first_logits else act
