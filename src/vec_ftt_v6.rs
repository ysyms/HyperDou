//! HyperDou v6: Rust 零拷贝并发 134-FSM 向量环境 (VecFttEnvV6)
//!
//! 核心特性：
//! 1. 严格对齐 ai/v6/ftt_model.py 的 15×8 局部观测槽位、15×10 全知 Oracle 槽位、30 维全局槽位；
//! 2. 内置三种规则模态（PURE_PLAY=0 / BID_123=1 / BID_123_DOUBLE=2）硬条件化；
//! 3. 成对镜像发牌控制变量（Paired-Deal Control Variate）：2k 与 2k+1 共享同副 54 张牌；
//! 4. 零拷贝反事实四分支叫分克隆（clone_counterfactual_bids）：单副牌瞬间分叉 {0,1,2,3} 四条平行宇宙；
//! 5. Rayon 多核并行推进 134 维微步，单步自动处理流局重置与完整结算回传。

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::cards::{full_deck, total_cards, CardCounts, EMPTY_CARDS, IDX_SMALL_JOKER, NUM_RANKS};
use crate::endgame_v6::{exact_ab_shared_tt, FastStateV6, LockFreeTT};
use crate::fsm134::{
    encode_play_move, Fsm134, FsmRules, FsmSubState, MacroAction, ACT_BID_0, ACT_DOUBLE_NO,
    ACT_DOUBLE_YES, NUM_FSM_ACTIONS,
};
use crate::game::{Action, DouDizhuGame, GameConfig, Phase, Role, ScoreMode};
use crate::moves::detect_move_type;

pub const FTT_LOCAL_OBS_SLOTS: usize = 8;
pub const FTT_LOCAL_ORA_SLOTS: usize = 10;
pub const FTT_GLOBAL_SLOTS: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RuleModeV6 {
    PurePlay = 0,
    Bid123 = 1,
    Bid123Double = 2,
}

#[inline]
fn max_deck_count(r: usize) -> u8 {
    if r >= IDX_SMALL_JOKER {
        1
    } else {
        4
    }
}

/// 当前行动者对应的三家座位序：(self_seat, down_seat, up_seat) 及角色编码
#[inline]
pub fn acting_seats_and_role(g: &DouDizhuGame) -> (usize, usize, usize, u8) {
    match g.phase {
        Phase::Bidding => {
            let s = g.bid_turn;
            (s, (s + 1) % 3, (s + 2) % 3, 3)
        }
        Phase::Doubling => {
            let role = match g.double_step {
                0 => Role::LandlordDown,
                1 => Role::LandlordUp,
                _ => Role::Landlord,
            };
            let r_idx = role as usize;
            let s = g.role_to_seat[r_idx];
            let d = g.role_to_seat[(r_idx + 1) % 3];
            let u = g.role_to_seat[(r_idx + 2) % 3];
            (s, d, u, r_idx as u8)
        }
        Phase::Playing | Phase::Over => {
            let r_idx = g.current_role as usize;
            let s = g.role_to_seat[r_idx];
            let d = g.role_to_seat[(r_idx + 1) % 3];
            let u = g.role_to_seat[(r_idx + 2) % 3];
            (s, d, u, r_idx as u8)
        }
    }
}

/// 单桌状态编码为 FTT 离散 token（零堆分配直写目标切片）
pub fn encode_ftt_tokens_into(
    g: &DouDizhuGame,
    fsm: &Fsm134,
    mode: RuleModeV6,
    out_local_obs: &mut [u8],   // len = 15 * 8 = 120
    out_local_ora: &mut [u8],   // len = 15 * 10 = 150
    out_global: &mut [u8],      // len = 30
) {
    let (s_self, s_down, s_up, role_code) = acting_seats_and_role(g);
    let hand_self = &g.seat_hands[s_self];
    let hand_down = &g.seat_hands[s_down];
    let hand_up = &g.seat_hands[s_up];

    let (played_self, played_down, played_up) = if g.phase == Phase::Bidding {
        (&EMPTY_CARDS, &EMPTY_CARDS, &EMPTY_CARDS)
    } else {
        let r0 = g.seat_to_role[s_self] as usize;
        let r1 = g.seat_to_role[s_down] as usize;
        let r2 = g.seat_to_role[s_up] as usize;
        (&g.played_by_role[r0], &g.played_by_role[r1], &g.played_by_role[r2])
    };

    let rival = if g.phase == Phase::Playing && g.consecutive_passes < 2 {
        &g.last_valid_move
    } else {
        &EMPTY_CARDS
    };
    let bottom_revealed = g.phase != Phase::Bidding;

    for r in 0..NUM_RANKS {
        let hs = hand_self[r].min(4);
        let ps = played_self[r].min(4);
        let pd = played_down[r].min(4);
        let pu = played_up[r].min(4);
        let bot = if bottom_revealed {
            g.three_landlord_cards_init[r].min(4)
        } else {
            5 // 未亮底专用码
        };
        let asm = fsm.assembling[r].min(4);
        let tbl = rival[r].min(4);
        let unseen = max_deck_count(r)
            .saturating_sub(hs)
            .saturating_sub(ps)
            .saturating_sub(pd)
            .saturating_sub(pu)
            .min(4);

        let ob = r * FTT_LOCAL_OBS_SLOTS;
        out_local_obs[ob] = hs;
        out_local_obs[ob + 1] = ps;
        out_local_obs[ob + 2] = pd;
        out_local_obs[ob + 3] = pu;
        out_local_obs[ob + 4] = bot;
        out_local_obs[ob + 5] = asm;
        out_local_obs[ob + 6] = tbl;
        out_local_obs[ob + 7] = unseen;

        let orb = r * FTT_LOCAL_ORA_SLOTS;
        out_local_ora[orb..orb + 8].copy_from_slice(&out_local_obs[ob..ob + 8]);
        out_local_ora[orb + 8] = hand_down[r].min(4);
        out_local_ora[orb + 9] = hand_up[r].min(4);
    }

    // 30 维全局状态槽位（严格对齐 0..31）
    out_global[0] = mode as u8;
    out_global[1] = match g.phase {
        Phase::Bidding => 0,
        Phase::Doubling => 1,
        Phase::Playing => {
            if g.consecutive_passes >= 2 || total_cards(rival) == 0 {
                2 // 自由领出
            } else {
                3 // 被动管压
            }
        }
        Phase::Over => 4,
    };
    out_global[2] = fsm.sub.state_id();
    out_global[3] = if bottom_revealed {
        g.role_to_seat[Role::Landlord as usize] as u8
    } else {
        3
    };
    out_global[4] = s_self as u8;
    out_global[5] = role_code;
    out_global[6] = (g.bid_info[0] + 1).clamp(0, 4) as u8;
    out_global[7] = (g.bid_info[1] + 1).clamp(0, 4) as u8;
    out_global[8] = (g.bid_info[2] + 1).clamp(0, 4) as u8;
    out_global[9] = g.highest_bid.min(3);

    let map_dbl = |m: i32| -> u8 {
        match m {
            1 => 0,
            2 => 1,
            _ => 2,
        }
    };
    out_global[10] = map_dbl(g.role_double_mult[0]);
    out_global[11] = map_dbl(g.role_double_mult[1]);
    out_global[12] = map_dbl(g.role_double_mult[2]);

    let mult_est = (g.highest_bid.max(1) as u32) * (1u32 << g.bomb_num.min(5));
    out_global[13] = (31 - mult_est.leading_zeros()).min(7) as u8;

    out_global[14] = total_cards(hand_self).min(20);
    out_global[15] = total_cards(hand_down).min(20);
    out_global[16] = total_cards(hand_up).min(20);

    if bottom_revealed {
        let r0 = g.seat_to_role[s_self] as usize;
        let r1 = g.seat_to_role[s_down] as usize;
        let r2 = g.seat_to_role[s_up] as usize;
        out_global[17] = g.role_bomb_num[r0].min(6) as u8;
        out_global[18] = g.role_bomb_num[r1].min(6) as u8;
        out_global[19] = g.role_bomb_num[r2].min(6) as u8;
    } else {
        out_global[17] = 0;
        out_global[18] = 0;
        out_global[19] = 0;
    }
    out_global[20] = g.bomb_num.min(8) as u8;

    let rdet = detect_move_type(rival);
    out_global[21] = rdet.move_type as u8;
    out_global[22] = rdet.rank.min(15) as u8;
    out_global[23] = rdet.chain_len.min(12) as u8;
    out_global[24] = g.consecutive_passes.min(2);

    // 组装前缀元信息槽位 25..28
    let (p_main, p_len, p_rem, p_minr) = match fsm.sub {
        FsmSubState::Idle | FsmSubState::NeedFour22Core | FsmSubState::NeedAirStart => (15, 0, 0, 0),
        FsmSubState::NeedTriple1Kicker { main } | FsmSubState::NeedTriple2Kicker { main } => {
            (main, 1, 1, 0)
        }
        FsmSubState::NeedFour2Kickers { main, rem, min_r }
        | FsmSubState::NeedFour22Kickers { main, rem, min_r } => (main, 1, rem, min_r),
        FsmSubState::NeedStraightEnd { start }
        | FsmSubState::NeedPairChainEnd { start }
        | FsmSubState::NeedAirEnd { start } => (start, 0, 1, start),
        FsmSubState::NeedAirModeOrKicker { start, len } => (start, len, len, 0),
        FsmSubState::NeedAir1Kickers {
            start,
            len,
            rem,
            min_r,
        }
        | FsmSubState::NeedAir2Kickers {
            start,
            len,
            rem,
            min_r,
        } => (start, len, rem, min_r),
    };
    out_global[25] = p_main.min(15);
    out_global[26] = p_len.min(12);
    out_global[27] = p_rem.min(8);
    out_global[28] = p_minr.min(15);
    out_global[29] = (g.step_count / 3).min(31) as u8;
}

/// 单桌 134-FSM 封装
#[derive(Clone)]
pub struct FttEnvSlot {
    pub game: DouDizhuGame,
    pub fsm: Fsm134,
    pub mode: RuleModeV6,
    pub ep_id: i64,
    pub pair_id: usize,
    pub is_mirror_b: bool,
}

impl FttEnvSlot {
    pub fn legal_mask(&self) -> [bool; NUM_FSM_ACTIONS] {
        match self.game.phase {
            Phase::Bidding => self.fsm.legal_mask_bidding(self.game.highest_bid),
            Phase::Doubling => self.fsm.legal_mask_doubling(),
            Phase::Playing => {
                let seat = self.game.role_to_seat[self.game.current_role as usize];
                let hand = &self.game.seat_hands[seat];
                let rival = if self.game.consecutive_passes >= 2 {
                    &EMPTY_CARDS
                } else {
                    &self.game.last_valid_move
                };
                self.fsm.legal_mask_play(hand, rival)
            }
            Phase::Over => {
                let mut m = [false; NUM_FSM_ACTIONS];
                m[0] = true;
                m
            }
        }
    }

    /// 执行 1 个 134 维微步；返回 `(macro_committed, episode_done)`
    pub fn step_micro(&mut self, action_id: usize) -> Result<(bool, bool), String> {
        match self.game.phase {
            Phase::Bidding | Phase::Doubling => {
                let macro_act = self.fsm.step_preplay(action_id)?;
                let g_act = match macro_act {
                    MacroAction::Bid(b) => Action::Bid(b),
                    MacroAction::Double(d) => Action::Double(if d { 1 } else { 0 }),
                    MacroAction::Play(_) => return Err("Play action in preplay phase".to_string()),
                };
                self.game.step(g_act)?;
                self.fsm.reset();
                Ok((true, self.game.phase == Phase::Over))
            }
            Phase::Playing => {
                if let Some(mv) = self.fsm.step_play(action_id)? {
                    self.game.step(Action::Play(mv))?;
                    Ok((true, self.game.phase == Phase::Over))
                } else {
                    Ok((false, false))
                }
            }
            Phase::Over => Ok((false, true)),
        }
    }

    /// 零拷贝反事实四分支叫分克隆：在 Bidding 阶段将当前同副牌瞬间克隆出全部合法叫分 {0..=3} 分支！
    pub fn clone_counterfactual_bids(&self) -> Vec<(u8, FttEnvSlot)> {
        if self.game.phase != Phase::Bidding {
            return Vec::new();
        }
        let mut branches = Vec::with_capacity(4);
        let hb = self.game.highest_bid;
        for b in 0u8..=3u8 {
            if b == 0 || b > hb {
                let mut cloned = self.clone();
                cloned
                    .game
                    .step(Action::Bid(b))
                    .expect("valid counterfactual bid");
                cloned.fsm.reset();
                branches.push((b, cloned));
            }
        }
        branches
    }
}

/// 高并发成对镜像 134-FSM 向量环境池
pub struct VecFttPoolV6 {
    pub slots: Vec<FttEnvSlot>,
    pub p_pure: f32,
    pub p_bid123: f32,
    pub rules: FsmRules,
    pub next_ep_id: i64,
    rng: SmallRng,
}

impl VecFttPoolV6 {
    pub fn new(
        num_envs: usize,
        p_pure: f32,
        p_bid123: f32,
        rules: FsmRules,
        seed: u64,
    ) -> Self {
        assert!(num_envs >= 2 && num_envs % 2 == 0, "num_envs must be even for paired deals");
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut slots = Vec::with_capacity(num_envs);
        let mut next_ep_id = 1i64;

        for pair_id in 0..(num_envs / 2) {
            let (s0, s1) = Self::sample_paired_deal(&mut rng, p_pure, p_bid123, rules, pair_id, &mut next_ep_id);
            slots.push(s0);
            slots.push(s1);
        }

        Self {
            slots,
            p_pure,
            p_bid123,
            rules,
            next_ep_id,
            rng,
        }
    }

    fn sample_mode(rng: &mut SmallRng, p_pure: f32, p_bid123: f32) -> RuleModeV6 {
        let u: f32 = rng.random();
        if u < p_pure {
            RuleModeV6::PurePlay
        } else if u < p_pure + p_bid123 {
            RuleModeV6::Bid123
        } else {
            RuleModeV6::Bid123Double
        }
    }

    pub fn init_game_with_deck(deck: &[u8; 54], mode: RuleModeV6) -> DouDizhuGame {
        let cfg = GameConfig {
            enable_double: mode == RuleModeV6::Bid123Double,
            allow_super_double: false,
            // PurePlay 与 Bid123Double 用经典指数 2^k 炸弹倍率；Bid123 字节级对齐 AlphaDou 官方 2k 线性倍率
            score_mode: match mode {
                RuleModeV6::Bid123 => ScoreMode::AlphaDou,
                RuleModeV6::PurePlay | RuleModeV6::Bid123Double => ScoreMode::Exponential,
            },
        };
        let mut g = DouDizhuGame::new(cfg);
        let mut hands = [EMPTY_CARDS; 3];
        for &c in &deck[0..17] {
            hands[0][c as usize] += 1;
        }
        for &c in &deck[17..34] {
            hands[1][c as usize] += 1;
        }
        for &c in &deck[34..51] {
            hands[2][c as usize] += 1;
        }
        let mut bottom = EMPTY_CARDS;
        for &c in &deck[51..54] {
            bottom[c as usize] += 1;
        }
        // 使用内部发牌逻辑初始化
        g.seat_hands = hands;
        g.three_landlord_cards_init = bottom;
        g.three_landlord_cards_rem = bottom;
        g.phase = Phase::Bidding;
        g.bid_turn = 0;
        g.bid_step_count = 0;
        g.bid_info = [-1, -1, -1];
        g.highest_bid = 0;
        g.is_draw = false;
        g.role_double_mult = [1, 1, 1];
        g.bomb_num = 0;
        g.role_bomb_num = [0, 0, 0];
        // PurePlay 对齐 FPDou/PerfectDou/DouZero 无春天纯出牌；Bid123/Bid123Double 开启标准春天/反春天翻倍
        g.spring = mode != RuleModeV6::PurePlay;
        g.spring_count_landlord = 0;
        g.spring_count_farmer = 0;
        g.step_count = 0;
        g.landlord_won = None;
        g.seat_scores = [0.0; 3];
        g.role_scores = [0.0; 3];
        g.played_by_role = [EMPTY_CARDS; 3];
        g.last_move_by_role = [EMPTY_CARDS; 3];
        g.last_valid_move = EMPTY_CARDS;
        g.consecutive_passes = 2;
        g.play_history.clear();
        g.pass_last_rival_by_role = [EMPTY_CARDS; 3];
        g.pass_min_single = [99; 3];
        g.pass_min_pair = [99; 3];
        g.pass_min_triple = [99; 3];
        g.pass_count_by_role = [0; 3];

        if mode == RuleModeV6::PurePlay {
            // 强制 0 号位固定坐庄（无叫分、无加倍，直接进入出牌）
            g.is_fixed_landlord_game = true;
            g.step(Action::Bid(3)).expect("pure play fixed landlord bid");
        } else {
            g.is_fixed_landlord_game = false;
        }
        g
    }

    fn sample_paired_deal(
        rng: &mut SmallRng,
        p_pure: f32,
        p_bid123: f32,
        rules: FsmRules,
        pair_id: usize,
        next_ep_id: &mut i64,
    ) -> (FttEnvSlot, FttEnvSlot) {
        let mut deck = full_deck();
        deck.shuffle(rng);
        let mode = Self::sample_mode(rng, p_pure, p_bid123);
        let g0 = Self::init_game_with_deck(&deck, mode);
        let g1 = g0.clone();

        let id0 = *next_ep_id;
        *next_ep_id += 1;
        let id1 = *next_ep_id;
        *next_ep_id += 1;

        (
            FttEnvSlot {
                game: g0,
                fsm: Fsm134::new(rules),
                mode,
                ep_id: id0,
                pair_id,
                is_mirror_b: false,
            },
            FttEnvSlot {
                game: g1,
                fsm: Fsm134::new(rules),
                mode,
                ep_id: id1,
                pair_id,
                is_mirror_b: true,
            },
        )
    }

    /// 批量零拷贝编码全部环境的 FTT 输入、Oracle 输入、全局输入与 134 维前瞻合法掩码
    pub fn observe_batch(
        &self,
        out_obs: &mut [u8],    // num_envs * 120
        out_ora: &mut [u8],    // num_envs * 150
        out_glob: &mut [u8],   // num_envs * 30
        out_masks: &mut [u8],  // num_envs * 134 (0/1)
        out_ep_ids: &mut [i64],
        out_roles: &mut [u8],
        out_seats: &mut [u8],
    ) {
        self.slots
            .par_iter()
            .zip(out_obs.par_chunks_mut(NUM_RANKS * FTT_LOCAL_OBS_SLOTS))
            .zip(out_ora.par_chunks_mut(NUM_RANKS * FTT_LOCAL_ORA_SLOTS))
            .zip(out_glob.par_chunks_mut(FTT_GLOBAL_SLOTS))
            .zip(out_masks.par_chunks_mut(NUM_FSM_ACTIONS))
            .zip(out_ep_ids.par_iter_mut())
            .zip(out_roles.par_iter_mut())
            .zip(out_seats.par_iter_mut())
            .for_each(|(((((((slot, ob), ora), gl), mk), ep), rl), st)| {
                encode_ftt_tokens_into(&slot.game, &slot.fsm, slot.mode, ob, ora, gl);
                let mask = slot.legal_mask();
                for a in 0..NUM_FSM_ACTIONS {
                    mk[a] = mask[a] as u8;
                }
                *ep = slot.ep_id;
                let (seat, _, _, rcode) = acting_seats_and_role(&slot.game);
                *rl = rcode;
                *st = seat as u8;
            });
    }

    /// 批量并行推进 1 个微步，并在成对两桌均完结（或单桌流局）时自动成对重发新牌！
    /// 返回每桌本步的 `(done, is_draw, seat_scores[3], macro_committed)`
    pub fn step_batch(
        &mut self,
        actions_134: &[usize],
    ) -> Vec<(bool, bool, [f32; 3], bool)> {
        let n = self.slots.len();
        assert_eq!(actions_134.len(), n);

        let step_res: Vec<(bool, bool, [f32; 3], bool)> = self
            .slots
            .par_iter_mut()
            .zip(actions_134.par_iter())
            .map(|(slot, &act)| {
                if slot.game.phase == Phase::Over {
                    return (true, slot.game.is_draw, slot.game.seat_scores, false);
                }
                let (committed, done) = slot
                    .step_micro(act)
                    .unwrap_or_else(|e| panic!("VecFttPoolV6 step error act={}: {}", act, e));
                (done, slot.game.is_draw, slot.game.seat_scores, committed)
            })
            .collect();

        // 成对重发：仅当某对 (2k, 2k+1) 均结束时用同副新牌成对重置（保证永远同牌面镜像对照！）
        // 注：单桌若先结束，其保持 Phase::Over 直到配对桌也结束（平均多等 1-3 步），避免配对脱节！
        for pair_id in 0..(n / 2) {
            let i0 = pair_id * 2;
            let i1 = i0 + 1;
            if self.slots[i0].game.phase == Phase::Over && self.slots[i1].game.phase == Phase::Over {
                let (s0, s1) = Self::sample_paired_deal(
                    &mut self.rng,
                    self.p_pure,
                    self.p_bid123,
                    self.rules,
                    pair_id,
                    &mut self.next_ep_id,
                );
                self.slots[i0] = s0;
                self.slots[i1] = s1;
            }
        }

        step_res
    }
}

/// 将外部环境牌值 (3..=14, 17=2, 20=小王, 30=大王) 转为内部 0..15 点数索引
#[inline]
pub fn env_card_to_rank(c: u8) -> Result<usize, String> {
    match c {
        3..=14 => Ok((c - 3) as usize),
        17 => Ok(12),
        20 => Ok(13),
        30 => Ok(14),
        _ => Err(format!("invalid env card code: {}", c)),
    }
}

/// 单局多老师对局回放后的紧凑微步轨迹（与 VecFttPoolV6 观测 100% 字节一致）
pub struct TeacherReplayV6 {
    pub obs: Vec<u8>,          // [N, 15, 8]
    pub ora: Vec<u8>,          // [N, 15, 10]
    pub glob: Vec<u8>,         // [N, 30]
    pub masks: Vec<u8>,        // [N, 134]
    pub acts: Vec<u8>,         // [N]
    pub roles: Vec<u8>,        // [N]
    pub targets: Vec<f32>,     // [N] 行动者视角的终局分值（残局区可覆写为精确胜负分）
    pub exact_flags: Vec<u8>,  // [N] 1 = Rust 精确残局覆写，0 = 实际终局回报
    pub num_micros: usize,
    pub num_macros: usize,
    pub exact_overwrites: usize,
}

/// 将外部教师一局对局 (FPDou / PerfectDou / AlphaDou / v5.5) 无损回放为 134-FSM 微步轨迹
/// - `first/second/third`: 各 17 张初始手牌（AlphaDou/FPDou 环境编码）
/// - `bottom`: 3 张底牌（环境编码）
/// - `bid_actions`: 若非空，先按顺序执行叫分 (0..=3) 与可选加倍 (0/1)
/// - `play_moves`: 完整出牌动作列表（空 vec 表示 PASS）
/// - `endgame_overwrite_cards`: 总余牌 <= 此阈值时，尝试用 64MB L3 无锁残局求解器给出零噪声完美信息分值（0 表示关闭）
pub fn replay_teacher_game_v6(
    first: &[u8],
    second: &[u8],
    third: &[u8],
    bottom: &[u8],
    bid_actions: &[u8],
    double_actions: &[u8],
    play_moves: &[Vec<u8>],
    mode: RuleModeV6,
    endgame_overwrite_cards: u8,
    endgame_node_budget: usize,
    shared_tt: Option<&LockFreeTT>,
) -> Result<TeacherReplayV6, String> {
    if first.len() != 17 || second.len() != 17 || third.len() != 17 || bottom.len() != 3 {
        return Err("invalid deal lengths (expected 17, 17, 17, 3)".to_string());
    }
    let mut deck = [0u8; 54];
    for (i, &c) in first.iter().enumerate() {
        deck[i] = env_card_to_rank(c)? as u8;
    }
    for (i, &c) in second.iter().enumerate() {
        deck[17 + i] = env_card_to_rank(c)? as u8;
    }
    for (i, &c) in third.iter().enumerate() {
        deck[34 + i] = env_card_to_rank(c)? as u8;
    }
    for (i, &c) in bottom.iter().enumerate() {
        deck[51 + i] = env_card_to_rank(c)? as u8;
    }

    let game = VecFttPoolV6::init_game_with_deck(&deck, mode);
    let mut slot = FttEnvSlot {
        game,
        fsm: Fsm134::new(FsmRules::default()),
        mode,
        ep_id: 1,
        pair_id: 0,
        is_mirror_b: false,
    };

    let mut obs: Vec<u8> = Vec::with_capacity(64 * NUM_RANKS * FTT_LOCAL_OBS_SLOTS);
    let mut ora: Vec<u8> = Vec::with_capacity(64 * NUM_RANKS * FTT_LOCAL_ORA_SLOTS);
    let mut glob: Vec<u8> = Vec::with_capacity(64 * FTT_GLOBAL_SLOTS);
    let mut masks: Vec<u8> = Vec::with_capacity(64 * NUM_FSM_ACTIONS);
    let mut acts: Vec<u8> = Vec::with_capacity(64);
    let mut roles: Vec<u8> = Vec::with_capacity(64);
    let mut step_seats: Vec<u8> = Vec::with_capacity(64);
    let mut exact_vals: Vec<Option<f32>> = Vec::with_capacity(64);
    let mut num_macros = 0usize;
    let mut exact_overwrites = 0usize;

    let mut local_obs_buf = [0u8; NUM_RANKS * FTT_LOCAL_OBS_SLOTS];
    let mut local_ora_buf = [0u8; NUM_RANKS * FTT_LOCAL_ORA_SLOTS];
    let mut glob_buf = [0u8; FTT_GLOBAL_SLOTS];

    let record_and_step = |slot: &mut FttEnvSlot,
                           act_id: usize,
                           exact_v: Option<f32>,
                           obs: &mut Vec<u8>,
                           ora: &mut Vec<u8>,
                           glob: &mut Vec<u8>,
                           masks: &mut Vec<u8>,
                           acts: &mut Vec<u8>,
                           roles: &mut Vec<u8>,
                           step_seats: &mut Vec<u8>,
                           exact_vals: &mut Vec<Option<f32>>,
                           local_obs_buf: &mut [u8; NUM_RANKS * FTT_LOCAL_OBS_SLOTS],
                           local_ora_buf: &mut [u8; NUM_RANKS * FTT_LOCAL_ORA_SLOTS],
                           glob_buf: &mut [u8; FTT_GLOBAL_SLOTS]|
     -> Result<(bool, bool), String> {
        encode_ftt_tokens_into(&slot.game, &slot.fsm, slot.mode, local_obs_buf, local_ora_buf, glob_buf);
        let mask = slot.legal_mask();
        if act_id >= NUM_FSM_ACTIONS || !mask[act_id] {
            return Err(format!(
                "illegal 134-FSM action {} in phase {:?} fsm {:?}",
                act_id, slot.game.phase, slot.fsm.sub
            ));
        }
        let (s_self, _, _, role_code) = acting_seats_and_role(&slot.game);
        obs.extend_from_slice(local_obs_buf);
        ora.extend_from_slice(local_ora_buf);
        glob.extend_from_slice(glob_buf);
        for &m in &mask {
            masks.push(m as u8);
        }
        acts.push(act_id as u8);
        roles.push(role_code);
        step_seats.push(s_self as u8);
        exact_vals.push(exact_v);
        slot.step_micro(act_id)
    };

    // 1. 回放叫分阶段（非 PurePlay 时）
    if mode != RuleModeV6::PurePlay {
        for &b in bid_actions {
            if slot.game.phase != Phase::Bidding {
                break;
            }
            let act_id = match b {
                0..=3 => ACT_BID_0 + b as usize,
                _ => return Err(format!("invalid bid action: {}", b)),
            };
            record_and_step(
                &mut slot, act_id, None, &mut obs, &mut ora, &mut glob, &mut masks,
                &mut acts, &mut roles, &mut step_seats, &mut exact_vals,
                &mut local_obs_buf, &mut local_ora_buf, &mut glob_buf,
            )?;
            num_macros += 1;
        }
    }

    // 2. 回放加倍阶段（Bid123Double 时）
    if mode == RuleModeV6::Bid123Double && slot.game.phase == Phase::Doubling {
        for &d in double_actions {
            if slot.game.phase != Phase::Doubling {
                break;
            }
            let act_id = if d == 0 { ACT_DOUBLE_NO } else { ACT_DOUBLE_YES };
            record_and_step(
                &mut slot, act_id, None, &mut obs, &mut ora, &mut glob, &mut masks,
                &mut acts, &mut roles, &mut step_seats, &mut exact_vals,
                &mut local_obs_buf, &mut local_ora_buf, &mut glob_buf,
            )?;
            num_macros += 1;
        }
    }

    // 3. 回放出牌阶段
    for mv_env in play_moves {
        if slot.game.phase != Phase::Playing {
            break;
        }
        let mut counts: CardCounts = EMPTY_CARDS;
        for &c in mv_env {
            counts[env_card_to_rank(c)?] += 1;
        }
        let micro_seq = encode_play_move(&counts)?;

        // 检查是否进入精确残局覆写区
        let mut macro_exact: Option<f32> = None;
        if endgame_overwrite_cards > 0 {
            if let Some(tt) = shared_tt {
                let s0 = slot.game.role_to_seat[0];
                let s1 = slot.game.role_to_seat[1];
                let s2 = slot.game.role_to_seat[2];
                let rem_total = total_cards(&slot.game.seat_hands[s0])
                    + total_cards(&slot.game.seat_hands[s1])
                    + total_cards(&slot.game.seat_hands[s2]);
                if rem_total <= endgame_overwrite_cards {
                    let st = FastStateV6 {
                        hands: [
                            slot.game.seat_hands[s0],
                            slot.game.seat_hands[s1],
                            slot.game.seat_hands[s2],
                        ],
                        turn: slot.game.current_role as usize,
                        last_move: slot.game.last_valid_move,
                        passes: slot.game.consecutive_passes,
                        bomb_num: slot.game.bomb_num as u8,
                    };
                    let mut budget = endgame_node_budget;
                    if let Some(win_ll) = exact_ab_shared_tt(&st, 48, &mut budget, tt) {
                        // 精确胜负转换为当前行动者视角的带倍率基线分值
                        let base = (slot.game.highest_bid.max(1) as f32)
                            * (1u32 << slot.game.bomb_num.min(5)) as f32;
                        let role_idx = slot.game.current_role as usize;
                        let mult = if role_idx == 0 {
                            2.0 * (slot.game.role_double_mult[0] as f32)
                        } else {
                            1.0 * (slot.game.role_double_mult[role_idx] as f32)
                        };
                        let sign = if role_idx == 0 {
                            win_ll as f32
                        } else {
                            -(win_ll as f32)
                        };
                        macro_exact = Some(sign * base * mult);
                        exact_overwrites += 1;
                    }
                }
            }
        }

        for &act_id in &micro_seq {
            record_and_step(
                &mut slot, act_id, macro_exact, &mut obs, &mut ora, &mut glob, &mut masks,
                &mut acts, &mut roles, &mut step_seats, &mut exact_vals,
                &mut local_obs_buf, &mut local_ora_buf, &mut glob_buf,
            )?;
        }
        num_macros += 1;
    }

    if slot.game.phase != Phase::Over {
        return Err(format!(
            "replayed game did not reach Phase::Over (ended in {:?}, step_count={})",
            slot.game.phase, slot.game.step_count
        ));
    }

    let num_micros = acts.len();
    let mut targets = Vec::with_capacity(num_micros);
    let mut exact_flags = Vec::with_capacity(num_micros);
    for i in 0..num_micros {
        let ep_sc = slot.game.seat_scores[step_seats[i] as usize];
        if let Some(ev) = exact_vals[i] {
            // 仅在终局回报符号与完美信息求解一致时采信终局精确倍率分，若教师打臭导致翻盘则用精确残局分纠正！
            let use_val = if (ev > 0.0 && ep_sc > 0.0) || (ev < 0.0 && ep_sc < 0.0) {
                ep_sc
            } else {
                ev
            };
            targets.push(use_val);
            exact_flags.push(1u8);
        } else {
            targets.push(ep_sc);
            exact_flags.push(0u8);
        }
    }

    Ok(TeacherReplayV6 {
        obs,
        ora,
        glob,
        masks,
        acts,
        roles,
        targets,
        exact_flags,
        num_micros,
        num_macros,
        exact_overwrites,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_vec_ftt_v6_paired_deals_and_counterfactual_bids() {
        let num_envs = 128;
        let mut pool = VecFttPoolV6::new(num_envs, 0.35, 0.30, FsmRules::default(), 2026);

        // 1. 验证初始成对镜像：每对 (2k, 2k+1) 拥有完全相同的三家初始手牌与底牌与规则模态！
        for pair_id in 0..(num_envs / 2) {
            let s0 = &pool.slots[pair_id * 2];
            let s1 = &pool.slots[pair_id * 2 + 1];
            assert_eq!(s0.game.seat_hands, s1.game.seat_hands);
            assert_eq!(s0.game.three_landlord_cards_init, s1.game.three_landlord_cards_init);
            assert_eq!(s0.mode, s1.mode);
            assert_ne!(s0.ep_id, s1.ep_id);
        }

        // 2. 验证反事实四分支叫分克隆：在 Bidding 桌上瞬间分叉出 4 个 {0, 1, 2, 3} 平行宇宙！
        let bid_slot = pool
            .slots
            .iter()
            .find(|s| s.game.phase == Phase::Bidding)
            .expect("expected at least one bidding slot");
        let branches = bid_slot.clone_counterfactual_bids();
        assert_eq!(branches.len(), 4, "Initial bidder must have all 4 bids 0..=3");
        assert_eq!(branches[0].0, 0);
        assert_eq!(branches[3].0, 3);
        assert_eq!(branches[3].1.game.highest_bid, 3);

        // 3. 跑 400 轮并发随机策略步进，验证零崩溃、零非法掩码、真实微步/完整对局吞吐
        let mut obs = vec![0u8; num_envs * NUM_RANKS * FTT_LOCAL_OBS_SLOTS];
        let mut ora = vec![0u8; num_envs * NUM_RANKS * FTT_LOCAL_ORA_SLOTS];
        let mut glob = vec![0u8; num_envs * FTT_GLOBAL_SLOTS];
        let mut masks = vec![0u8; num_envs * NUM_FSM_ACTIONS];
        let mut ep_ids = vec![0i64; num_envs];
        let mut roles = vec![0u8; num_envs];
        let mut seats = vec![0u8; num_envs];
        let mut acts = vec![0usize; num_envs];

        let mut rng = SmallRng::seed_from_u64(999);
        let mut completed_games = 0u64;
        let mut total_macros = 0u64;
        let mut total_micros = 0u64;

        let t0 = Instant::now();
        for _ in 0..400 {
            pool.observe_batch(
                &mut obs,
                &mut ora,
                &mut glob,
                &mut masks,
                &mut ep_ids,
                &mut roles,
                &mut seats,
            );
            for e in 0..num_envs {
                let m = &masks[e * NUM_FSM_ACTIONS..(e + 1) * NUM_FSM_ACTIONS];
                let mut legal = [0usize; NUM_FSM_ACTIONS];
                let mut cnt = 0usize;
                for a in 0..NUM_FSM_ACTIONS {
                    if m[a] != 0 {
                        legal[cnt] = a;
                        cnt += 1;
                    }
                }
                assert!(cnt >= 1, "Zero legal actions in VecFttPoolV6 env {}", e);
                acts[e] = legal[rng.random_range(0..cnt)];
            }
            let res = pool.step_batch(&acts);
            for (done, _draw, _sc, committed) in res {
                total_micros += 1;
                if committed {
                    total_macros += 1;
                    if done {
                        completed_games += 1;
                    }
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "[VecFttPoolV6] PASS: 128 envs × 400 steps ({} micros, {} macros, {} games finished) in {:.3}s ({:.0} micro-steps/s, ratio={:.3}x)",
            total_micros,
            total_macros,
            completed_games,
            dt,
            total_micros as f64 / dt,
            total_micros as f64 / total_macros.max(1) as f64
        );
        assert!(completed_games >= 100, "Too few completed games: {}", completed_games);
    }

    #[test]
    fn test_replay_teacher_game_and_exact_endgame_overwrite() {
        // 先用随机完整对局验证 replay_teacher_game_v6 字节精确性 + 精确残局覆写
        let mut deck = full_deck();
        let mut rng = SmallRng::seed_from_u64(42);
        deck.shuffle(&mut rng);
        let rank_to_env = |r: u8| -> u8 {
            match r {
                0..=11 => r + 3,
                12 => 17,
                13 => 20,
                14 => 30,
                _ => unreachable!(),
            }
        };
        let first: Vec<u8> = deck[0..17].iter().map(|&r| rank_to_env(r)).collect();
        let second: Vec<u8> = deck[17..34].iter().map(|&r| rank_to_env(r)).collect();
        let third: Vec<u8> = deck[34..51].iter().map(|&r| rank_to_env(r)).collect();
        let bottom: Vec<u8> = deck[51..54].iter().map(|&r| rank_to_env(r)).collect();

        // 先正常跑一局收集合法宏动作序列
        let mut g = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::PurePlay);
        let mut play_moves: Vec<Vec<u8>> = Vec::new();
        while g.phase == Phase::Playing {
            let seat = g.role_to_seat[g.current_role as usize];
            let rival = if g.consecutive_passes >= 2 { EMPTY_CARDS } else { g.last_valid_move };
            let legal = crate::moves::generate_legal_moves(&g.seat_hands[seat], &rival);
            let mv = legal[rng.random_range(0..legal.len())];
            let mut env_cards = Vec::new();
            for r in 0..NUM_RANKS {
                for _ in 0..mv[r] {
                    env_cards.push(rank_to_env(r as u8));
                }
            }
            play_moves.push(env_cards);
            g.step(Action::Play(mv)).unwrap();
        }
        assert_eq!(g.phase, Phase::Over);

        let tt = LockFreeTT::new_pow2(16); // 测试用 1 MB 轻量化 TT
        let rep = replay_teacher_game_v6(
            &first,
            &second,
            &third,
            &bottom,
            &[],
            &[],
            &play_moves,
            RuleModeV6::PurePlay,
            18,
            50_000,
            Some(&tt),
        )
        .expect("replay_teacher_game_v6 must succeed on valid game");

        assert!(rep.num_micros >= rep.num_macros);
        assert_eq!(rep.obs.len(), rep.num_micros * NUM_RANKS * FTT_LOCAL_OBS_SLOTS);
        assert_eq!(rep.ora.len(), rep.num_micros * NUM_RANKS * FTT_LOCAL_ORA_SLOTS);
        assert_eq!(rep.glob.len(), rep.num_micros * FTT_GLOBAL_SLOTS);
        assert_eq!(rep.masks.len(), rep.num_micros * NUM_FSM_ACTIONS);
        assert!(rep.exact_overwrites >= 1, "expected at least 1 exact endgame overwrite <=18 cards");
        println!(
            "[TeacherReplayV6] PASS: macros={}, micros={} ({:.2}x), exact_overwrites={}",
            rep.num_macros,
            rep.num_micros,
            rep.num_micros as f64 / rep.num_macros.max(1) as f64,
            rep.exact_overwrites
        );
    }

    #[test]
    fn test_rule_modes_spring_multiplier_and_bottom_visibility() {
        let deck = full_deck();
        // 1) 叫分阶段严禁暴露底牌 (bot == 5)，叫分完毕后 3 席全部公开底牌
        let mut g_bid = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::Bid123);
        let fsm = Fsm134::new(FsmRules::default());
        let mut obs = [0u8; NUM_RANKS * FTT_LOCAL_OBS_SLOTS];
        let mut ora = [0u8; NUM_RANKS * FTT_LOCAL_ORA_SLOTS];
        let mut glob = [0u8; FTT_GLOBAL_SLOTS];
        encode_ftt_tokens_into(&g_bid, &fsm, RuleModeV6::Bid123, &mut obs, &mut ora, &mut glob);
        for r in 0..NUM_RANKS {
            assert_eq!(obs[r * FTT_LOCAL_OBS_SLOTS + 4], 5, "bidding must hide bottom cards");
        }
        g_bid.step(Action::Bid(3)).unwrap();
        // 验证地主、下家农民、上家农民都能看到完整公开的 3 张底牌
        for role in [Role::Landlord, Role::LandlordDown, Role::LandlordUp] {
            g_bid.current_role = role;
            encode_ftt_tokens_into(&g_bid, &fsm, RuleModeV6::Bid123, &mut obs, &mut ora, &mut glob);
            let mut sum_bot = 0u8;
            for r in 0..NUM_RANKS {
                assert_eq!(obs[r * FTT_LOCAL_OBS_SLOTS + 4], g_bid.three_landlord_cards_init[r]);
                sum_bot += obs[r * FTT_LOCAL_OBS_SLOTS + 4];
            }
            assert_eq!(sum_bot, 3, "all 3 seats must see exact 3 revealed bottom cards");
        }

        // 2) 验证模式计分与春天/反春天开关
        let g_pure = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::PurePlay);
        assert!(!g_pure.spring, "PurePlay must disable spring to match DouZero/PerfectDou/FPDou");
        assert_eq!(g_pure.config.score_mode, ScoreMode::Exponential);

        let g_b123 = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::Bid123);
        assert!(g_b123.spring, "Bid123 must enable spring to match AlphaDou game.py");
        assert_eq!(g_b123.config.score_mode, ScoreMode::AlphaDou);

        let g_full = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::Bid123Double);
        assert!(g_full.spring, "Bid123Double must enable spring");
        assert_eq!(g_full.config.score_mode, ScoreMode::Exponential);

        // 3) 构造极端真春天 vs 3 炸倍率检查 (PurePlay=8x vs Bid123=6x+spring)
        let mut gp = g_pure.clone();
        gp.bomb_num = 3;
        gp.seat_hands[0] = EMPTY_CARDS;
        gp.seat_hands[0][0] = 1; // 地主只剩一张 3 直接走完
        gp.step(Action::Play(gp.seat_hands[0])).unwrap();
        // PurePlay: bid=3, 3 bombs exponential=8x, no spring => LL=+2*3*8=+48, FM=-24
        assert!(!gp.spring);
        assert_eq!(gp.seat_scores, [48.0, -24.0, -24.0]);

        let mut gb = VecFttPoolV6::init_game_with_deck(&deck, RuleModeV6::Bid123);
        gb.step(Action::Bid(3)).unwrap();
        gb.bomb_num = 3;
        gb.seat_hands[0] = EMPTY_CARDS;
        gb.seat_hands[0][0] = 1; // 农民 0 出牌，地主一把赢 => 真春天 (k = 3 + 1 = 4, AlphaDou 线性 2*4 = 8x)
        gb.step(Action::Play(gb.seat_hands[0])).unwrap();
        assert!(gb.spring);
        assert_eq!(gb.seat_scores, [48.0, -24.0, -24.0]);
        assert!((gb.seat_scores.iter().sum::<f32>()).abs() < 1e-6);
    }
}
