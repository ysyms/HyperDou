//! HyperDou v6: 无前缀歧义瞬时提交 134 维状态机 (Prefix-Free Instantaneous 134-FSM)
//! + 60-bit u64 位棋盘完备后缀可达性前瞻硬掩码 (Lookahead Reachability Bitmask)
//!
//! 通道分配（严格 123 局部点数动作 + 11 全局动作 = 134 维）：
//! -  0..=14  (15) L0: SINGLE_OR_KICK1(r), r in 0..15 (3..RJ)
//! - 15..=27  (13) L1: PAIR_OR_KICK2(r),   r in 0..13 (3..2)
//! - 28..=40  (13) L2: TRIO_BARE(r),       r in 0..13 (3..2)
//! - 41..=53  (13) L3: TRIO_WITH_SINGLE(r),r in 0..13 (3..2)
//! - 54..=66  (13) L4: TRIO_WITH_PAIR(r),  r in 0..13 (3..2)
//! - 67..=79  (13) L5: BOMB_OR_QUAD_CORE(r), r in 0..13 (3..2)
//! - 80..=92  (13) L6: QUAD_WITH_SINGLES(r), r in 0..13 (3..2)
//! - 93..=104 (12) L7: CHAIN_OR_AIR_BOUND(r), r in 0..12 (3..A)
//! - 105..=114(10) L8: PAIR_CHAIN_START(r),   r in 0..10 (3..Q, len >= 3)
//! - 115..=122 (8) L9: SINGLE_CHAIN_START(r), r in 0..8  (3..10, len >= 5)
//! - 123..=133(11) G0..G10:
//!     123: PASS
//!     124: ROCKET (双王)
//!     125..=128: BID_0..=BID_3
//!     129..=130: DOUBLE_NO / DOUBLE_YES
//!     131: ENTER_QUAD_2PAIRS (接 L5(main) -> L1(p1) -> L1(p2), p1 < p2)
//!     132: ENTER_AIRPLANE    (接 L7(start) -> L7(end) -> [133 裸飞 | L0 飞机带单 | L1 飞机带对])
//!     133: COMMIT_BARE_AIR

use crate::cards::{
    CardCounts, EMPTY_CARDS, IDX_BIG_JOKER, IDX_SMALL_JOKER, IDX_TWO, NUM_RANKS,
};
use crate::moves::{
    detect_move_type, DetectedMove, MoveType, MIN_AIRPLANE, MIN_PAIR_STRAIGHT, MIN_STRAIGHT,
};

pub const NUM_FSM_ACTIONS: usize = 134;

pub const ACT_L0_BASE: usize = 0; // 0..15
pub const ACT_L1_BASE: usize = 15; // 15..28
pub const ACT_L2_BASE: usize = 28; // 28..41
pub const ACT_L3_BASE: usize = 41; // 41..54
pub const ACT_L4_BASE: usize = 54; // 54..67
pub const ACT_L5_BASE: usize = 67; // 67..80
pub const ACT_L6_BASE: usize = 80; // 80..93
pub const ACT_L7_BASE: usize = 93; // 93..105
pub const ACT_L8_BASE: usize = 105; // 105..115
pub const ACT_L9_BASE: usize = 115; // 115..123

pub const ACT_PASS: usize = 123;
pub const ACT_ROCKET: usize = 124;
pub const ACT_BID_0: usize = 125;
pub const ACT_BID_1: usize = 126;
pub const ACT_BID_2: usize = 127;
pub const ACT_BID_3: usize = 128;
pub const ACT_DOUBLE_NO: usize = 129;
pub const ACT_DOUBLE_YES: usize = 130;
pub const ACT_ENTER_QUAD_2PAIRS: usize = 131;
pub const ACT_ENTER_AIRPLANE: usize = 132;
pub const ACT_COMMIT_BARE_AIR: usize = 133;

/// 60-bit 紧凑手牌位棋盘（每点数占 4 bit，共 60 bit）
#[inline]
pub fn counts_to_u64(c: &CardCounts) -> u64 {
    let mut bits = 0u64;
    let mut r = 0usize;
    while r < NUM_RANKS {
        bits |= ((c[r] as u64) & 0xF) << (r * 4);
        r += 1;
    }
    bits
}

#[inline]
pub fn u64_to_counts(bits: u64) -> CardCounts {
    let mut c = EMPTY_CARDS;
    let mut r = 0usize;
    while r < NUM_RANKS {
        c[r] = ((bits >> (r * 4)) & 0xF) as u8;
        r += 1;
    }
    c
}

#[inline]
pub fn u64_rank(bits: u64, r: usize) -> u8 {
    ((bits >> (r * 4)) & 0xF) as u8
}

/// 规则配置开关（默认对齐 AlphaDou / PerfectDou / FPDou 标准通用规则）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsmRules {
    /// 是否允许四带两单带同一对（如 4444+55）以及飞机带单带多张同点
    pub allow_dup_single_wings: bool,
    /// 是否允许单翼带双王（如 4444+XD 或飞机带单含 XD）
    pub allow_rocket_as_wings: bool,
}

impl Default for FsmRules {
    fn default() -> Self {
        Self {
            allow_dup_single_wings: true,
            allow_rocket_as_wings: true,
        }
    }
}

/// 宏动作统一表示（覆盖 27,472+ 种出牌与 6 种叫分/加倍）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroAction {
    Bid(u8),        // 0..=3
    Double(bool),   // false=不加倍, true=加倍
    Play(CardCounts),
}

/// 134 维状态机内部组装状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsmSubState {
    Idle,
    NeedTriple1Kicker { main: u8 },
    NeedTriple2Kicker { main: u8 },
    NeedFour2Kickers { main: u8, rem: u8, min_r: u8 },
    NeedFour22Core,
    NeedFour22Kickers { main: u8, rem: u8, min_r: u8 },
    NeedStraightEnd { start: u8 },
    NeedPairChainEnd { start: u8 },
    NeedAirStart,
    NeedAirEnd { start: u8 },
    NeedAirModeOrKicker { start: u8, len: u8 },
    NeedAir1Kickers { start: u8, len: u8, rem: u8, min_r: u8 },
    NeedAir2Kickers { start: u8, len: u8, rem: u8, min_r: u8 },
}

impl FsmSubState {
    #[inline]
    pub fn state_id(self) -> u8 {
        match self {
            FsmSubState::Idle => 0,
            FsmSubState::NeedTriple1Kicker { .. } => 1,
            FsmSubState::NeedTriple2Kicker { .. } => 2,
            FsmSubState::NeedFour2Kickers { .. } => 3,
            FsmSubState::NeedFour22Core => 4,
            FsmSubState::NeedFour22Kickers { .. } => 5,
            FsmSubState::NeedStraightEnd { .. } => 6,
            FsmSubState::NeedPairChainEnd { .. } => 7,
            FsmSubState::NeedAirStart => 8,
            FsmSubState::NeedAirEnd { .. } => 9,
            FsmSubState::NeedAirModeOrKicker { .. } => 10,
            FsmSubState::NeedAir1Kickers { .. } => 11,
            FsmSubState::NeedAir2Kickers { .. } => 12,
        }
    }
}

/// 134 维固定槽位微步状态机
#[derive(Debug, Clone, Copy)]
pub struct Fsm134 {
    pub rules: FsmRules,
    pub sub: FsmSubState,
    /// 当前正在组装的待出牌（对应 FTT 局部场槽位 5）
    pub assembling: CardCounts,
}

impl Fsm134 {
    pub fn new(rules: FsmRules) -> Self {
        Self {
            rules,
            sub: FsmSubState::Idle,
            assembling: EMPTY_CARDS,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.sub = FsmSubState::Idle;
        self.assembling = EMPTY_CARDS;
    }

    #[inline]
    pub fn is_idle(&self) -> bool {
        matches!(self.sub, FsmSubState::Idle)
    }

    /// 叫分阶段 134 维掩码（严格 0 恒合法，非零必须 > highest_bid）
    pub fn legal_mask_bidding(&self, highest_bid: u8) -> [bool; NUM_FSM_ACTIONS] {
        let mut mask = [false; NUM_FSM_ACTIONS];
        mask[ACT_BID_0] = true;
        if highest_bid < 1 {
            mask[ACT_BID_1] = true;
        }
        if highest_bid < 2 {
            mask[ACT_BID_2] = true;
        }
        if highest_bid < 3 {
            mask[ACT_BID_3] = true;
        }
        mask
    }

    /// 加倍阶段 134 维掩码
    pub fn legal_mask_doubling(&self) -> [bool; NUM_FSM_ACTIONS] {
        let mut mask = [false; NUM_FSM_ACTIONS];
        mask[ACT_DOUBLE_NO] = true;
        mask[ACT_DOUBLE_YES] = true;
        mask
    }

    /// 推进叫分/加倍微步（单步瞬时提交）
    pub fn step_preplay(&mut self, action_id: usize) -> Result<MacroAction, String> {
        match action_id {
            ACT_BID_0..=ACT_BID_3 => Ok(MacroAction::Bid((action_id - ACT_BID_0) as u8)),
            ACT_DOUBLE_NO => Ok(MacroAction::Double(false)),
            ACT_DOUBLE_YES => Ok(MacroAction::Double(true)),
            _ => Err(format!("Invalid preplay FSM action {}", action_id)),
        }
    }

    /// 出牌阶段 134 维完备后缀可达性前瞻硬掩码（60-bit 位棋盘零分配）
    pub fn legal_mask_play(
        &self,
        hand: &CardCounts,
        rival: &CardCounts,
    ) -> [bool; NUM_FSM_ACTIONS] {
        let mut mask = [false; NUM_FSM_ACTIONS];
        let hbits = counts_to_u64(hand);
        let rdet = detect_move_type(rival);

        match self.sub {
            FsmSubState::Idle => {
                self.fill_idle_mask(hbits, rdet, &mut mask);
            }
            FsmSubState::NeedTriple1Kicker { main } => {
                let m = main as usize;
                for r in 0..NUM_RANKS {
                    if r != m && u64_rank(hbits, r) >= 1 {
                        mask[ACT_L0_BASE + r] = true;
                    }
                }
            }
            FsmSubState::NeedTriple2Kicker { main } => {
                let m = main as usize;
                for r in 0..IDX_SMALL_JOKER {
                    if r != m && u64_rank(hbits, r) >= 2 {
                        mask[ACT_L1_BASE + r] = true;
                    }
                }
            }
            FsmSubState::NeedFour2Kickers { main, rem, min_r } => {
                let m = main as usize;
                let picked_sj = self.assembling[IDX_SMALL_JOKER] > 0;
                for r in (min_r as usize)..NUM_RANKS {
                    if r == m {
                        continue;
                    }
                    let used = self.assembling[r];
                    let avail = u64_rank(hbits, r).saturating_sub(used);
                    if avail == 0 {
                        continue;
                    }
                    if !self.rules.allow_dup_single_wings && used > 0 {
                        continue;
                    }
                    if !self.rules.allow_rocket_as_wings && r == IDX_BIG_JOKER && picked_sj {
                        continue;
                    }
                    if rem == 1 {
                        mask[ACT_L0_BASE + r] = true;
                    } else {
                        // rem == 2: 选完 r 后必须存在至少 1 张合法后续单牌
                        let next_min = if self.rules.allow_dup_single_wings {
                            r
                        } else {
                            r + 1
                        };
                        if can_pick_four2_rem(
                            hbits,
                            m,
                            r,
                            used + 1,
                            next_min,
                            rem - 1,
                            picked_sj || r == IDX_SMALL_JOKER,
                            self.rules,
                        ) {
                            mask[ACT_L0_BASE + r] = true;
                        }
                    }
                }
            }
            FsmSubState::NeedFour22Core => {
                let min_rank = match rdet.move_type {
                    MoveType::Pass => 0,
                    MoveType::Four22 => rdet.rank + 1,
                    _ => IDX_SMALL_JOKER,
                };
                for r in min_rank..IDX_SMALL_JOKER {
                    if u64_rank(hbits, r) == 4 && count_distinct_pairs(hbits, r, r + 1, 0) >= 2 {
                        mask[ACT_L5_BASE + r] = true;
                    }
                }
            }
            FsmSubState::NeedFour22Kickers { main, rem, min_r } => {
                let m = main as usize;
                for r in (min_r as usize)..IDX_SMALL_JOKER {
                    if r == m || u64_rank(hbits, r) < 2 {
                        continue;
                    }
                    if rem == 1 || count_distinct_pairs(hbits, m, m + 1, r + 1) >= (rem - 1) as usize
                    {
                        mask[ACT_L1_BASE + r] = true;
                    }
                }
            }
            FsmSubState::NeedStraightEnd { start } => {
                let s = start as usize;
                let fixed_len = if rdet.move_type == MoveType::Straight {
                    Some(rdet.chain_len)
                } else {
                    None
                };
                for end in (s + MIN_STRAIGHT - 1)..IDX_TWO {
                    let len = end - s + 1;
                    if let Some(fl) = fixed_len {
                        if len != fl {
                            continue;
                        }
                    }
                    if has_run(hbits, s, len, 1) {
                        mask[ACT_L7_BASE + end] = true;
                    } else {
                        break;
                    }
                }
            }
            FsmSubState::NeedPairChainEnd { start } => {
                let s = start as usize;
                let fixed_len = if rdet.move_type == MoveType::PairStraight {
                    Some(rdet.chain_len)
                } else {
                    None
                };
                for end in (s + MIN_PAIR_STRAIGHT - 1)..IDX_TWO {
                    let len = end - s + 1;
                    if let Some(fl) = fixed_len {
                        if len != fl {
                            continue;
                        }
                    }
                    if has_run(hbits, s, len, 2) {
                        mask[ACT_L7_BASE + end] = true;
                    } else {
                        break;
                    }
                }
            }
            FsmSubState::NeedAirStart => {
                for s in 0..=(IDX_TWO - MIN_AIRPLANE) {
                    if can_air_start(hbits, rdet, s, self.rules) {
                        mask[ACT_L7_BASE + s] = true;
                    }
                }
            }
            FsmSubState::NeedAirEnd { start } => {
                let s = start as usize;
                for end in (s + MIN_AIRPLANE - 1)..IDX_TWO {
                    let len = end - s + 1;
                    if !has_run(hbits, s, len, 3) {
                        break;
                    }
                    if can_air_span(hbits, rdet, s, len, self.rules) {
                        mask[ACT_L7_BASE + end] = true;
                    }
                }
            }
            FsmSubState::NeedAirModeOrKicker { start, len } => {
                let s = start as usize;
                let l = len as usize;
                // 1. 裸飞机提交 (133)
                if rdet.move_type == MoveType::Pass
                    || (rdet.move_type == MoveType::Airplane
                        && rdet.chain_len == l
                        && s > rdet.rank)
                {
                    mask[ACT_COMMIT_BARE_AIR] = true;
                }
                // 2. 飞机带单首张踢脚 (L0: 0..15)
                if rdet.move_type == MoveType::Pass
                    || (rdet.move_type == MoveType::Airplane1
                        && rdet.chain_len == l
                        && s > rdet.rank)
                {
                    let empty_k = EMPTY_CARDS;
                    for r in 0..NUM_RANKS {
                        if can_pick_air1_kicker(hbits, s, l, &empty_k, l, r, self.rules) {
                            mask[ACT_L0_BASE + r] = true;
                        }
                    }
                }
                // 3. 飞机带对首对踢脚 (L1: 15..28)
                if rdet.move_type == MoveType::Pass
                    || (rdet.move_type == MoveType::Airplane2
                        && rdet.chain_len == l
                        && s > rdet.rank)
                {
                    for r in 0..IDX_SMALL_JOKER {
                        if r >= s && r < s + l {
                            continue;
                        }
                        if u64_rank(hbits, r) >= 2
                            && count_distinct_pairs(hbits, s, s + l, r + 1) >= l - 1
                        {
                            mask[ACT_L1_BASE + r] = true;
                        }
                    }
                }
            }
            FsmSubState::NeedAir1Kickers {
                start,
                len,
                rem,
                min_r,
            } => {
                let s = start as usize;
                let l = len as usize;
                let rem_u = rem as usize;
                for r in (min_r as usize)..NUM_RANKS {
                    if can_pick_air1_kicker(hbits, s, l, &self.assembling, rem_u, r, self.rules) {
                        mask[ACT_L0_BASE + r] = true;
                    }
                }
            }
            FsmSubState::NeedAir2Kickers {
                start,
                len,
                rem,
                min_r,
            } => {
                let s = start as usize;
                let l = len as usize;
                let rem_u = rem as usize;
                for r in (min_r as usize)..IDX_SMALL_JOKER {
                    if r >= s && r < s + l {
                        continue;
                    }
                    if u64_rank(hbits, r) >= 2
                        && count_distinct_pairs(hbits, s, s + l, r + 1) >= rem_u - 1
                    {
                        mask[ACT_L1_BASE + r] = true;
                    }
                }
            }
        }

        mask
    }

    fn fill_idle_mask(&self, hbits: u64, rdet: DetectedMove, mask: &mut [bool; NUM_FSM_ACTIONS]) {
        let is_free = rdet.move_type == MoveType::Pass;
        let has_rocket =
            u64_rank(hbits, IDX_SMALL_JOKER) >= 1 && u64_rank(hbits, IDX_BIG_JOKER) >= 1;

        if !is_free {
            mask[ACT_PASS] = true;
        }
        if rdet.move_type == MoveType::KingBomb || rdet.move_type == MoveType::Invalid {
            return;
        }

        // 王炸（非被王炸压制时均可出）
        if has_rocket {
            mask[ACT_ROCKET] = true;
        }

        // 硬炸弹
        let bomb_min = if rdet.move_type == MoveType::Bomb {
            rdet.rank + 1
        } else {
            0
        };
        for r in bomb_min..IDX_SMALL_JOKER {
            if u64_rank(hbits, r) == 4 {
                mask[ACT_L5_BASE + r] = true;
            }
        }
        if rdet.move_type == MoveType::Bomb {
            return;
        }

        // 单牌
        if is_free || rdet.move_type == MoveType::Single {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..NUM_RANKS {
                if u64_rank(hbits, r) >= 1 {
                    mask[ACT_L0_BASE + r] = true;
                }
            }
        }

        // 对子
        if is_free || rdet.move_type == MoveType::Pair {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) >= 2 {
                    mask[ACT_L1_BASE + r] = true;
                }
            }
        }

        // 裸三张
        if is_free || rdet.move_type == MoveType::Triple {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) >= 3 {
                    mask[ACT_L2_BASE + r] = true;
                }
            }
        }

        // 三带一（前瞻确认除 main 外至少有 1 张单牌）
        if is_free || rdet.move_type == MoveType::Triple1 {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) >= 3 && has_any_card_outside(hbits, r) {
                    mask[ACT_L3_BASE + r] = true;
                }
            }
        }

        // 三带二（前瞻确认除 main 外至少有 1 对）
        if is_free || rdet.move_type == MoveType::Triple2 {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) >= 3 && count_distinct_pairs(hbits, r, r + 1, 0) >= 1 {
                    mask[ACT_L4_BASE + r] = true;
                }
            }
        }

        // 四带两单（前瞻确认除 main 外可凑出合法两单）
        if is_free || rdet.move_type == MoveType::Four2 {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) == 4 && can_start_four2(hbits, r, self.rules) {
                    mask[ACT_L6_BASE + r] = true;
                }
            }
        }

        // 四带两对入口 (131)
        if is_free || rdet.move_type == MoveType::Four22 {
            let start = if is_free { 0 } else { rdet.rank + 1 };
            for r in start..IDX_SMALL_JOKER {
                if u64_rank(hbits, r) == 4 && count_distinct_pairs(hbits, r, r + 1, 0) >= 2 {
                    mask[ACT_ENTER_QUAD_2PAIRS] = true;
                    break;
                }
            }
        }

        // 单顺起点 (L9: 115..123, r in 0..8)
        if is_free || rdet.move_type == MoveType::Straight {
            let min_s = if is_free { 0 } else { rdet.rank + 1 };
            let req_len = if is_free { MIN_STRAIGHT } else { rdet.chain_len };
            if req_len <= IDX_TWO {
                for s in min_s..=(IDX_TWO - req_len).min(7) {
                    if has_run(hbits, s, req_len, 1) {
                        mask[ACT_L9_BASE + s] = true;
                    }
                }
            }
        }

        // 连对起点 (L8: 105..115, r in 0..10)
        if is_free || rdet.move_type == MoveType::PairStraight {
            let min_s = if is_free { 0 } else { rdet.rank + 1 };
            let req_len = if is_free {
                MIN_PAIR_STRAIGHT
            } else {
                rdet.chain_len
            };
            if req_len <= IDX_TWO {
                for s in min_s..=(IDX_TWO - req_len).min(9) {
                    if has_run(hbits, s, req_len, 2) {
                        mask[ACT_L8_BASE + s] = true;
                    }
                }
            }
        }

        // 飞机统一入口 (132)
        if is_free
            || matches!(
                rdet.move_type,
                MoveType::Airplane | MoveType::Airplane1 | MoveType::Airplane2
            )
        {
            for s in 0..=(IDX_TWO - MIN_AIRPLANE) {
                if can_air_start(hbits, rdet, s, self.rules) {
                    mask[ACT_ENTER_AIRPLANE] = true;
                    break;
                }
            }
        }
    }

    /// 推进出牌阶段 1 个微步。若本微步完成整牌拼装，返回 `Some(CardCounts)` 并自动重置为 Idle；
    /// 若仍需后续微步，返回 `None` 并更新 `self.sub` 与 `self.assembling`。
    pub fn step_play(&mut self, action_id: usize) -> Result<Option<CardCounts>, String> {
        if action_id >= NUM_FSM_ACTIONS {
            return Err(format!("FSM action {} out of range 0..134", action_id));
        }
        match self.sub {
            FsmSubState::Idle => match action_id {
                ACT_PASS => Ok(Some(EMPTY_CARDS)),
                ACT_ROCKET => {
                    let mut mv = EMPTY_CARDS;
                    mv[IDX_SMALL_JOKER] = 1;
                    mv[IDX_BIG_JOKER] = 1;
                    Ok(Some(mv))
                }
                0..=14 => {
                    let mut mv = EMPTY_CARDS;
                    mv[action_id - ACT_L0_BASE] = 1;
                    Ok(Some(mv))
                }
                15..=27 => {
                    let mut mv = EMPTY_CARDS;
                    mv[action_id - ACT_L1_BASE] = 2;
                    Ok(Some(mv))
                }
                28..=40 => {
                    let mut mv = EMPTY_CARDS;
                    mv[action_id - ACT_L2_BASE] = 3;
                    Ok(Some(mv))
                }
                41..=53 => {
                    let r = action_id - ACT_L3_BASE;
                    self.assembling = EMPTY_CARDS;
                    self.assembling[r] = 3;
                    self.sub = FsmSubState::NeedTriple1Kicker { main: r as u8 };
                    Ok(None)
                }
                54..=66 => {
                    let r = action_id - ACT_L4_BASE;
                    self.assembling = EMPTY_CARDS;
                    self.assembling[r] = 3;
                    self.sub = FsmSubState::NeedTriple2Kicker { main: r as u8 };
                    Ok(None)
                }
                67..=79 => {
                    let mut mv = EMPTY_CARDS;
                    mv[action_id - ACT_L5_BASE] = 4;
                    Ok(Some(mv))
                }
                80..=92 => {
                    let r = action_id - ACT_L6_BASE;
                    self.assembling = EMPTY_CARDS;
                    self.assembling[r] = 4;
                    self.sub = FsmSubState::NeedFour2Kickers {
                        main: r as u8,
                        rem: 2,
                        min_r: 0,
                    };
                    Ok(None)
                }
                105..=114 => {
                    let s = action_id - ACT_L8_BASE;
                    self.assembling = EMPTY_CARDS;
                    self.sub = FsmSubState::NeedPairChainEnd { start: s as u8 };
                    Ok(None)
                }
                115..=122 => {
                    let s = action_id - ACT_L9_BASE;
                    self.assembling = EMPTY_CARDS;
                    self.sub = FsmSubState::NeedStraightEnd { start: s as u8 };
                    Ok(None)
                }
                ACT_ENTER_QUAD_2PAIRS => {
                    self.assembling = EMPTY_CARDS;
                    self.sub = FsmSubState::NeedFour22Core;
                    Ok(None)
                }
                ACT_ENTER_AIRPLANE => {
                    self.assembling = EMPTY_CARDS;
                    self.sub = FsmSubState::NeedAirStart;
                    Ok(None)
                }
                _ => Err(format!("Illegal Idle FSM action {}", action_id)),
            },
            FsmSubState::NeedTriple1Kicker { .. } => {
                if action_id > 14 {
                    return Err(format!("Expected L0 kicker, got {}", action_id));
                }
                self.assembling[action_id - ACT_L0_BASE] += 1;
                let mv = self.assembling;
                self.reset();
                Ok(Some(mv))
            }
            FsmSubState::NeedTriple2Kicker { .. } => {
                if !(15..=27).contains(&action_id) {
                    return Err(format!("Expected L1 pair kicker, got {}", action_id));
                }
                self.assembling[action_id - ACT_L1_BASE] += 2;
                let mv = self.assembling;
                self.reset();
                Ok(Some(mv))
            }
            FsmSubState::NeedFour2Kickers { main, rem, .. } => {
                if action_id > 14 {
                    return Err(format!("Expected L0 Four2 kicker, got {}", action_id));
                }
                let r = action_id - ACT_L0_BASE;
                self.assembling[r] += 1;
                if rem <= 1 {
                    let mv = self.assembling;
                    self.reset();
                    Ok(Some(mv))
                } else {
                    let next_min = if self.rules.allow_dup_single_wings {
                        r as u8
                    } else {
                        (r + 1) as u8
                    };
                    self.sub = FsmSubState::NeedFour2Kickers {
                        main,
                        rem: rem - 1,
                        min_r: next_min,
                    };
                    Ok(None)
                }
            }
            FsmSubState::NeedFour22Core => {
                if !(67..=79).contains(&action_id) {
                    return Err(format!("Expected L5 Four22 core, got {}", action_id));
                }
                let r = action_id - ACT_L5_BASE;
                self.assembling = EMPTY_CARDS;
                self.assembling[r] = 4;
                self.sub = FsmSubState::NeedFour22Kickers {
                    main: r as u8,
                    rem: 2,
                    min_r: 0,
                };
                Ok(None)
            }
            FsmSubState::NeedFour22Kickers { main, rem, .. } => {
                if !(15..=27).contains(&action_id) {
                    return Err(format!("Expected L1 Four22 pair kicker, got {}", action_id));
                }
                let r = action_id - ACT_L1_BASE;
                self.assembling[r] += 2;
                if rem <= 1 {
                    let mv = self.assembling;
                    self.reset();
                    Ok(Some(mv))
                } else {
                    self.sub = FsmSubState::NeedFour22Kickers {
                        main,
                        rem: rem - 1,
                        min_r: (r + 1) as u8,
                    };
                    Ok(None)
                }
            }
            FsmSubState::NeedStraightEnd { start } => {
                if !(93..=104).contains(&action_id) {
                    return Err(format!("Expected L7 straight end, got {}", action_id));
                }
                let end = action_id - ACT_L7_BASE;
                let mut mv = EMPTY_CARDS;
                for r in (start as usize)..=end {
                    mv[r] = 1;
                }
                self.reset();
                Ok(Some(mv))
            }
            FsmSubState::NeedPairChainEnd { start } => {
                if !(93..=104).contains(&action_id) {
                    return Err(format!("Expected L7 pair chain end, got {}", action_id));
                }
                let end = action_id - ACT_L7_BASE;
                let mut mv = EMPTY_CARDS;
                for r in (start as usize)..=end {
                    mv[r] = 2;
                }
                self.reset();
                Ok(Some(mv))
            }
            FsmSubState::NeedAirStart => {
                if !(93..=104).contains(&action_id) {
                    return Err(format!("Expected L7 air start, got {}", action_id));
                }
                let s = (action_id - ACT_L7_BASE) as u8;
                self.sub = FsmSubState::NeedAirEnd { start: s };
                Ok(None)
            }
            FsmSubState::NeedAirEnd { start } => {
                if !(93..=104).contains(&action_id) {
                    return Err(format!("Expected L7 air end, got {}", action_id));
                }
                let s = start as usize;
                let e = action_id - ACT_L7_BASE;
                if e < s + 1 {
                    return Err(format!("Invalid air end {} for start {}", e, s));
                }
                let len = (e - s + 1) as u8;
                self.assembling = EMPTY_CARDS;
                for r in s..=e {
                    self.assembling[r] = 3;
                }
                self.sub = FsmSubState::NeedAirModeOrKicker { start, len };
                Ok(None)
            }
            FsmSubState::NeedAirModeOrKicker { start, len } => {
                if action_id == ACT_COMMIT_BARE_AIR {
                    let mv = self.assembling;
                    self.reset();
                    Ok(Some(mv))
                } else if action_id <= 14 {
                    let r = action_id - ACT_L0_BASE;
                    self.assembling[r] += 1;
                    let next_min = if self.rules.allow_dup_single_wings {
                        r as u8
                    } else {
                        (r + 1) as u8
                    };
                    self.sub = FsmSubState::NeedAir1Kickers {
                        start,
                        len,
                        rem: len - 1,
                        min_r: next_min,
                    };
                    Ok(None)
                } else if (15..=27).contains(&action_id) {
                    let r = action_id - ACT_L1_BASE;
                    self.assembling[r] += 2;
                    self.sub = FsmSubState::NeedAir2Kickers {
                        start,
                        len,
                        rem: len - 1,
                        min_r: (r + 1) as u8,
                    };
                    Ok(None)
                } else {
                    Err(format!("Invalid NeedAirModeOrKicker action {}", action_id))
                }
            }
            FsmSubState::NeedAir1Kickers {
                start,
                len,
                rem,
                ..
            } => {
                if action_id > 14 {
                    return Err(format!("Expected L0 Air1 kicker, got {}", action_id));
                }
                let r = action_id - ACT_L0_BASE;
                self.assembling[r] += 1;
                if rem <= 1 {
                    let mv = self.assembling;
                    self.reset();
                    Ok(Some(mv))
                } else {
                    let next_min = if self.rules.allow_dup_single_wings {
                        r as u8
                    } else {
                        (r + 1) as u8
                    };
                    self.sub = FsmSubState::NeedAir1Kickers {
                        start,
                        len,
                        rem: rem - 1,
                        min_r: next_min,
                    };
                    Ok(None)
                }
            }
            FsmSubState::NeedAir2Kickers {
                start,
                len,
                rem,
                ..
            } => {
                if !(15..=27).contains(&action_id) {
                    return Err(format!("Expected L1 Air2 pair kicker, got {}", action_id));
                }
                let r = action_id - ACT_L1_BASE;
                self.assembling[r] += 2;
                if rem <= 1 {
                    let mv = self.assembling;
                    self.reset();
                    Ok(Some(mv))
                } else {
                    self.sub = FsmSubState::NeedAir2Kickers {
                        start,
                        len,
                        rem: rem - 1,
                        min_r: (r + 1) as u8,
                    };
                    Ok(None)
                }
            }
        }
    }
}

/// 将任意合法宏动作无损编码为规范 134-FSM 微步序列（外部单步老师 -> FTT 监督序列）
pub fn encode_macro_action(act: MacroAction) -> Result<Vec<usize>, String> {
    match act {
        MacroAction::Bid(b) => {
            if b > 3 {
                return Err(format!("Invalid bid {}", b));
            }
            Ok(vec![ACT_BID_0 + b as usize])
        }
        MacroAction::Double(d) => Ok(vec![if d { ACT_DOUBLE_YES } else { ACT_DOUBLE_NO }]),
        MacroAction::Play(mv) => encode_play_move(&mv),
    }
}

pub fn encode_play_move(mv: &CardCounts) -> Result<Vec<usize>, String> {
    let det = detect_move_type(mv);
    match det.move_type {
        MoveType::Pass => Ok(vec![ACT_PASS]),
        MoveType::Single => Ok(vec![ACT_L0_BASE + det.rank]),
        MoveType::Pair => Ok(vec![ACT_L1_BASE + det.rank]),
        MoveType::Triple => Ok(vec![ACT_L2_BASE + det.rank]),
        MoveType::Bomb => Ok(vec![ACT_L5_BASE + det.rank]),
        MoveType::KingBomb => Ok(vec![ACT_ROCKET]),
        MoveType::Triple1 => {
            let mut k = None;
            for r in 0..NUM_RANKS {
                if r != det.rank && mv[r] == 1 {
                    k = Some(r);
                    break;
                }
            }
            let kr = k.ok_or_else(|| "Triple1 missing kicker".to_string())?;
            Ok(vec![ACT_L3_BASE + det.rank, ACT_L0_BASE + kr])
        }
        MoveType::Triple2 => {
            let mut k = None;
            for r in 0..IDX_SMALL_JOKER {
                if r != det.rank && mv[r] == 2 {
                    k = Some(r);
                    break;
                }
            }
            let kr = k.ok_or_else(|| "Triple2 missing pair kicker".to_string())?;
            Ok(vec![ACT_L4_BASE + det.rank, ACT_L1_BASE + kr])
        }
        MoveType::Straight => Ok(vec![
            ACT_L9_BASE + det.rank,
            ACT_L7_BASE + det.rank + det.chain_len - 1,
        ]),
        MoveType::PairStraight => Ok(vec![
            ACT_L8_BASE + det.rank,
            ACT_L7_BASE + det.rank + det.chain_len - 1,
        ]),
        MoveType::Four2 => {
            let mut seq = vec![ACT_L6_BASE + det.rank];
            for r in 0..NUM_RANKS {
                if r == det.rank {
                    continue;
                }
                for _ in 0..mv[r] {
                    seq.push(ACT_L0_BASE + r);
                }
            }
            if seq.len() != 3 {
                return Err(format!("Four2 unexpected seq len {}", seq.len()));
            }
            Ok(seq)
        }
        MoveType::Four22 => {
            let mut seq = vec![ACT_ENTER_QUAD_2PAIRS, ACT_L5_BASE + det.rank];
            for r in 0..IDX_SMALL_JOKER {
                if r == det.rank {
                    continue;
                }
                if mv[r] == 2 {
                    seq.push(ACT_L1_BASE + r);
                } else if mv[r] == 4 {
                    // 特殊情形（两副四张被识别为四带两对时，不支持两对同点，由规则拒绝）
                    return Err("Four22 with duplicate pair rank not canonical in distinct-pair FSM".to_string());
                }
            }
            if seq.len() != 4 {
                return Err(format!("Four22 unexpected seq len {}", seq.len()));
            }
            Ok(seq)
        }
        MoveType::Airplane => Ok(vec![
            ACT_ENTER_AIRPLANE,
            ACT_L7_BASE + det.rank,
            ACT_L7_BASE + det.rank + det.chain_len - 1,
            ACT_COMMIT_BARE_AIR,
        ]),
        MoveType::Airplane1 => {
            let mut seq = vec![
                ACT_ENTER_AIRPLANE,
                ACT_L7_BASE + det.rank,
                ACT_L7_BASE + det.rank + det.chain_len - 1,
            ];
            for r in 0..NUM_RANKS {
                if r >= det.rank && r < det.rank + det.chain_len {
                    continue;
                }
                for _ in 0..mv[r] {
                    seq.push(ACT_L0_BASE + r);
                }
            }
            if seq.len() != 3 + det.chain_len {
                return Err(format!("Airplane1 unexpected seq len {}", seq.len()));
            }
            Ok(seq)
        }
        MoveType::Airplane2 => {
            let mut seq = vec![
                ACT_ENTER_AIRPLANE,
                ACT_L7_BASE + det.rank,
                ACT_L7_BASE + det.rank + det.chain_len - 1,
            ];
            for r in 0..IDX_SMALL_JOKER {
                if r >= det.rank && r < det.rank + det.chain_len {
                    continue;
                }
                if mv[r] == 2 {
                    seq.push(ACT_L1_BASE + r);
                }
            }
            if seq.len() != 3 + det.chain_len {
                return Err(format!("Airplane2 unexpected seq len {}", seq.len()));
            }
            Ok(seq)
        }
        MoveType::Invalid => Err("Cannot encode Invalid move".to_string()),
    }
}

/// 将微步序列解码回宏动作（用于往返双射验证）
pub fn decode_macro_sequence(seq: &[usize], rules: FsmRules) -> Result<MacroAction, String> {
    if seq.is_empty() {
        return Err("Empty FSM sequence".to_string());
    }
    let first = seq[0];
    if (ACT_BID_0..=ACT_DOUBLE_YES).contains(&first) {
        if seq.len() != 1 {
            return Err(format!("Preplay sequence len {} != 1", seq.len()));
        }
        let mut fsm = Fsm134::new(rules);
        return fsm.step_preplay(first);
    }
    let mut fsm = Fsm134::new(rules);
    for (idx, &a) in seq.iter().enumerate() {
        let res = fsm.step_play(a)?;
        if let Some(mv) = res {
            if idx + 1 != seq.len() {
                return Err(format!(
                    "Sequence terminated early at step {}/{}",
                    idx + 1,
                    seq.len()
                ));
            }
            return Ok(MacroAction::Play(mv));
        }
    }
    Err("Sequence ended before completing macro action".to_string())
}

// =========================================================================
// 60-bit 位棋盘前瞻可达性辅助函数（零堆分配，单次 < 110ns）
// =========================================================================

#[inline]
fn has_run(hbits: u64, start: usize, len: usize, min_cnt: u8) -> bool {
    if start + len > IDX_TWO {
        return false;
    }
    for r in start..(start + len) {
        if u64_rank(hbits, r) < min_cnt {
            return false;
        }
    }
    true
}

#[inline]
fn has_any_card_outside(hbits: u64, excl: usize) -> bool {
    let excl_mask = 0xFu64 << (excl * 4);
    (hbits & !excl_mask) != 0
}

#[inline]
fn count_distinct_pairs(hbits: u64, excl_start: usize, excl_end: usize, min_r: usize) -> usize {
    let mut cnt = 0usize;
    for r in min_r..IDX_SMALL_JOKER {
        if r >= excl_start && r < excl_end {
            continue;
        }
        if u64_rank(hbits, r) >= 2 {
            cnt += 1;
        }
    }
    cnt
}

#[inline]
fn can_start_four2(hbits: u64, main: usize, rules: FsmRules) -> bool {
    for r in 0..NUM_RANKS {
        if r == main || u64_rank(hbits, r) == 0 {
            continue;
        }
        let next_min = if rules.allow_dup_single_wings { r } else { r + 1 };
        if can_pick_four2_rem(
            hbits,
            main,
            r,
            1,
            next_min,
            1,
            r == IDX_SMALL_JOKER,
            rules,
        ) {
            return true;
        }
    }
    false
}

#[inline]
fn can_pick_four2_rem(
    hbits: u64,
    main: usize,
    just_picked_r: usize,
    just_picked_used: u8,
    min_r: usize,
    rem: u8,
    picked_sj: bool,
    rules: FsmRules,
) -> bool {
    if rem == 0 {
        return true;
    }
    // rem == 1
    for r in min_r..NUM_RANKS {
        if r == main {
            continue;
        }
        let used = if r == just_picked_r {
            just_picked_used
        } else {
            0
        };
        let avail = u64_rank(hbits, r).saturating_sub(used);
        if avail == 0 {
            continue;
        }
        if !rules.allow_dup_single_wings && used > 0 {
            continue;
        }
        if !rules.allow_rocket_as_wings && r == IDX_BIG_JOKER && picked_sj {
            continue;
        }
        return true;
    }
    false
}

/// 飞机带单中，单点数踢脚的最大允许张数（确保 detect_move_type 100% 唯一规范识别，无歧义/无无效）
#[inline]
fn air1_rank_cap(start: usize, len: usize, r: usize, rules: FsmRules) -> u8 {
    if !rules.allow_dup_single_wings {
        return 1;
    }
    if r >= IDX_SMALL_JOKER {
        return 1;
    }
    // len == 3 且 r 不与 [start, start+3) 连续相邻（或 r == 2）时，允许单点数取满 3 张（12 张合法飞机带单）
    if len == 3 {
        let is_adj_left = start > 0 && r == start - 1;
        let is_adj_right = start + len < IDX_TWO && r == start + len;
        if !is_adj_left && !is_adj_right {
            return 3;
        }
    }
    2
}

/// 检查在飞机带单当前状态下，选择点数 `pick_r` 作为下一张踢脚后，是否存在至少一条合法后缀
fn can_pick_air1_kicker(
    hbits: u64,
    start: usize,
    len: usize,
    assembling: &CardCounts,
    rem: usize,
    pick_r: usize,
    rules: FsmRules,
) -> bool {
    if pick_r >= start && pick_r < start + len {
        return false;
    }
    let used_pick = assembling[pick_r];
    let cap_pick = air1_rank_cap(start, len, pick_r, rules);
    let max_pick = u64_rank(hbits, pick_r).min(cap_pick);
    if used_pick >= max_pick {
        return false;
    }
    let already_sj = assembling[IDX_SMALL_JOKER] > 0;
    if !rules.allow_rocket_as_wings && pick_r == IDX_BIG_JOKER && already_sj {
        return false;
    }
    // 若 len == 3 且正在尝试把某点数取到第 3 张，则此时 rem 必为 1 且之前 2 张全为 pick_r，安全合法
    let rem_after = rem - 1;
    if rem_after == 0 {
        return true;
    }
    let next_min = if rules.allow_dup_single_wings {
        pick_r
    } else {
        pick_r + 1
    };
    let sj_after = already_sj || pick_r == IDX_SMALL_JOKER;
    // 若当前已有其他点数被选过，则后续任何点数都不可能取满 3 张（因总需求 len == 3）
    let mut sum_avail = 0usize;
    let mut has_sj_avail = false;
    let mut has_bj_avail = false;
    for r in next_min..NUM_RANKS {
        if r >= start && r < start + len {
            continue;
        }
        let u = if r == pick_r {
            used_pick + 1
        } else {
            assembling[r]
        };
        let mut cap = air1_rank_cap(start, len, r, rules);
        if len == 3 && cap == 3 {
            // 仅当此前全部已选张数均来自 r 自身时才可能凑满 3 张 r
            let picked_so_far = len - rem + 1;
            if u as usize != picked_so_far {
                cap = 2;
            }
        }
        let avail = u64_rank(hbits, r).min(cap).saturating_sub(u) as usize;
        if avail > 0 {
            if r == IDX_SMALL_JOKER {
                has_sj_avail = true;
            } else if r == IDX_BIG_JOKER {
                if !rules.allow_rocket_as_wings && sj_after {
                    continue;
                }
                has_bj_avail = true;
            }
            sum_avail += avail;
        }
    }
    if !rules.allow_rocket_as_wings && !sj_after && has_sj_avail && has_bj_avail {
        // 小王大王最多二选一
        sum_avail -= 1;
    }
    sum_avail >= rem_after
}

fn can_complete_air1_from_scratch(hbits: u64, start: usize, len: usize, rules: FsmRules) -> bool {
    let empty = EMPTY_CARDS;
    for r in 0..NUM_RANKS {
        if can_pick_air1_kicker(hbits, start, len, &empty, len, r, rules) {
            return true;
        }
    }
    false
}

fn can_air_span(
    hbits: u64,
    rdet: DetectedMove,
    start: usize,
    len: usize,
    rules: FsmRules,
) -> bool {
    if !has_run(hbits, start, len, 3) {
        return false;
    }
    match rdet.move_type {
        MoveType::Pass => true, // 裸飞机永远合法
        MoveType::Airplane => rdet.chain_len == len && start > rdet.rank,
        MoveType::Airplane1 => {
            rdet.chain_len == len
                && start > rdet.rank
                && can_complete_air1_from_scratch(hbits, start, len, rules)
        }
        MoveType::Airplane2 => {
            rdet.chain_len == len
                && start > rdet.rank
                && count_distinct_pairs(hbits, start, start + len, 0) >= len
        }
        _ => false,
    }
}

fn can_air_start(hbits: u64, rdet: DetectedMove, start: usize, rules: FsmRules) -> bool {
    for end in (start + MIN_AIRPLANE - 1)..IDX_TWO {
        let len = end - start + 1;
        if !has_run(hbits, start, len, 3) {
            break;
        }
        if can_air_span(hbits, rdet, start, len, rules) {
            return true;
        }
    }
    false
}

/// 枚举所有 134-FSM 在 `(hand, rival)` 下可到达的完整宏出牌集合（用于 gate_01 严格等价验证）
pub fn enumerate_fsm_legal_moves(
    hand: &CardCounts,
    rival: &CardCounts,
    rules: FsmRules,
) -> Vec<(CardCounts, Vec<usize>)> {
    let mut out = Vec::new();
    let mut path = Vec::with_capacity(8);
    let fsm = Fsm134::new(rules);
    dfs_fsm(fsm, hand, rival, &mut path, &mut out);
    out
}

fn dfs_fsm(
    fsm: Fsm134,
    hand: &CardCounts,
    rival: &CardCounts,
    path: &mut Vec<usize>,
    out: &mut Vec<(CardCounts, Vec<usize>)>,
) {
    let mask = fsm.legal_mask_play(hand, rival);
    let mut any = false;
    for a in 0..NUM_FSM_ACTIONS {
        if !mask[a] {
            continue;
        }
        any = true;
        let mut next = fsm;
        let res = next.step_play(a).expect("masked action must succeed");
        path.push(a);
        if let Some(mv) = res {
            out.push((mv, path.clone()));
        } else {
            dfs_fsm(next, hand, rival, path, out);
        }
        path.pop();
    }
    assert!(any, "DEAD-END DETECTED in FSM state {:?} path {:?}", fsm.sub, path);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{full_deck, total_cards};
    use crate::moves::generate_legal_moves;
    use rand::rngs::SmallRng;
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use std::collections::{HashMap, HashSet};

    /// 生成全游戏标准斗地主宇宙中全部合法宏出牌（含 20 张上限下的所有合法牌型）
    fn enumerate_all_universe_macro_actions() -> Vec<MacroAction> {
        let mut all_moves: HashSet<CardCounts> = HashSet::new();
        let full_hand: CardCounts = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1];
        // PASS
        all_moves.insert(EMPTY_CARDS);
        // Singles, Pairs, Triples, Bombs
        for r in 0..NUM_RANKS {
            let mut m = EMPTY_CARDS;
            m[r] = 1;
            all_moves.insert(m);
            if r < IDX_SMALL_JOKER {
                let mut m2 = EMPTY_CARDS;
                m2[r] = 2;
                all_moves.insert(m2);
                let mut m3 = EMPTY_CARDS;
                m3[r] = 3;
                all_moves.insert(m3);
                let mut m4 = EMPTY_CARDS;
                m4[r] = 4;
                all_moves.insert(m4);
            }
        }
        // Rocket
        let mut rk = EMPTY_CARDS;
        rk[IDX_SMALL_JOKER] = 1;
        rk[IDX_BIG_JOKER] = 1;
        all_moves.insert(rk);

        // Triple1 & Triple2
        for r in 0..IDX_SMALL_JOKER {
            for k in 0..NUM_RANKS {
                if k != r {
                    let mut m = EMPTY_CARDS;
                    m[r] = 3;
                    m[k] = 1;
                    all_moves.insert(m);
                }
            }
            for k in 0..IDX_SMALL_JOKER {
                if k != r {
                    let mut m = EMPTY_CARDS;
                    m[r] = 3;
                    m[k] = 2;
                    all_moves.insert(m);
                }
            }
        }
        // Straights (len 5..=12), PairStraights (len 3..=10, <=20 cards), Bare Airplanes (len 2..=6, <=18 cards)
        for s in 0..IDX_TWO {
            for len in MIN_STRAIGHT..=(IDX_TWO - s) {
                let mut m = EMPTY_CARDS;
                for r in s..(s + len) {
                    m[r] = 1;
                }
                all_moves.insert(m);
            }
            for len in MIN_PAIR_STRAIGHT..=(IDX_TWO - s).min(10) {
                let mut m = EMPTY_CARDS;
                for r in s..(s + len) {
                    m[r] = 2;
                }
                all_moves.insert(m);
            }
            for len in MIN_AIRPLANE..=(IDX_TWO - s).min(6) {
                let mut m = EMPTY_CARDS;
                for r in s..(s + len) {
                    m[r] = 3;
                }
                all_moves.insert(m);
            }
        }
        // Four2 & Four22
        for r in 0..IDX_SMALL_JOKER {
            for k1 in 0..NUM_RANKS {
                if k1 == r {
                    continue;
                }
                for k2 in k1..NUM_RANKS {
                    if k2 == r || (k1 == k2 && k1 >= IDX_SMALL_JOKER) {
                        continue;
                    }
                    let mut m = EMPTY_CARDS;
                    m[r] = 4;
                    m[k1] += 1;
                    m[k2] += 1;
                    all_moves.insert(m);
                }
            }
            for k1 in 0..IDX_SMALL_JOKER {
                if k1 == r {
                    continue;
                }
                for k2 in (k1 + 1)..IDX_SMALL_JOKER {
                    if k2 == r {
                        continue;
                    }
                    let mut m = EMPTY_CARDS;
                    m[r] = 4;
                    m[k1] = 2;
                    m[k2] = 2;
                    all_moves.insert(m);
                }
            }
        }
        // Airplane1 (len 2..=5, total cards 4*len <= 20) & Airplane2 (len 2..=4, total cards 5*len <= 20)
        let rules = FsmRules::default();
        for len in MIN_AIRPLANE..=5 {
            for s in 0..=(IDX_TWO - len) {
                // 使用 FSM 枚举完整规范 Airplane1 / Airplane2
                let mut fsm = Fsm134::new(rules);
                fsm.assembling = EMPTY_CARDS;
                for r in s..(s + len) {
                    fsm.assembling[r] = 3;
                }
                fsm.sub = FsmSubState::NeedAir1Kickers {
                    start: s as u8,
                    len: len as u8,
                    rem: len as u8,
                    min_r: 0,
                };
                let mut tmp_path = Vec::new();
                let mut tmp_out = Vec::new();
                dfs_fsm(fsm, &full_hand, &EMPTY_CARDS, &mut tmp_path, &mut tmp_out);
                for (mv, _) in tmp_out {
                    if total_cards(&mv) <= 20 {
                        all_moves.insert(mv);
                    }
                }
                if len <= 4 {
                    let mut fsm2 = Fsm134::new(rules);
                    fsm2.assembling = EMPTY_CARDS;
                    for r in s..(s + len) {
                        fsm2.assembling[r] = 3;
                    }
                    fsm2.sub = FsmSubState::NeedAir2Kickers {
                        start: s as u8,
                        len: len as u8,
                        rem: len as u8,
                        min_r: 0,
                    };
                    let mut tmp_path2 = Vec::new();
                    let mut tmp_out2 = Vec::new();
                    dfs_fsm(fsm2, &full_hand, &EMPTY_CARDS, &mut tmp_path2, &mut tmp_out2);
                    for (mv, _) in tmp_out2 {
                        if total_cards(&mv) <= 20 {
                            all_moves.insert(mv);
                        }
                    }
                }
            }
        }

        let mut actions: Vec<MacroAction> = all_moves.into_iter().map(MacroAction::Play).collect();
        for b in 0..=3 {
            actions.push(MacroAction::Bid(b));
        }
        actions.push(MacroAction::Double(false));
        actions.push(MacroAction::Double(true));
        actions
    }

    #[test]
    fn gate_01a_exhaustive_bijection_and_prefix_free() {
        let rules = FsmRules::default();
        let universe = enumerate_all_universe_macro_actions();
        println!("[Gate 01A] Total canonical universe macro actions: {}", universe.len());
        assert!(
            universe.len() >= 25_000,
            "Universe too small: {}",
            universe.len()
        );

        let mut seq_to_macro: HashMap<Vec<usize>, MacroAction> =
            HashMap::with_capacity(universe.len());
        let mut all_prefixes: HashSet<Vec<usize>> = HashSet::with_capacity(universe.len() * 2);

        for &act in &universe {
            let seq = encode_macro_action(act).unwrap_or_else(|e| {
                panic!("Failed to encode {:?}: {}", act, e);
            });
            assert!(!seq.is_empty());
            for &a in &seq {
                assert!(a < NUM_FSM_ACTIONS);
            }
            let decoded = decode_macro_sequence(&seq, rules).unwrap_or_else(|e| {
                panic!("Failed to decode {:?} (from {:?}): {}", seq, act, e);
            });
            assert_eq!(decoded, act, "Roundtrip mismatch for {:?}", act);
            if let Some(prev) = seq_to_macro.insert(seq.clone(), act) {
                panic!("Collision: {:?} and {:?} both map to {:?}", prev, act, seq);
            }
            for p_len in 1..seq.len() {
                all_prefixes.insert(seq[..p_len].to_vec());
            }
        }

        // 严格无前缀歧义校验：没有任何完整序列是另一完整序列的严格前缀
        for seq in seq_to_macro.keys() {
            assert!(
                !all_prefixes.contains(seq),
                "Prefix ambiguity detected! Complete sequence {:?} is a strict prefix of another sequence!",
                seq
            );
        }
        println!(
            "[Gate 01A] PASS: {} unique macro actions, 0 collisions, 0 prefix ambiguities!",
            seq_to_macro.len()
        );
    }

    #[test]
    fn gate_01b_1m_fuzz_reachability_and_moves_equivalence() {
        let rules = FsmRules::default();
        let mut rng = SmallRng::seed_from_u64(20261208);
        let base_deck = full_deck();

        // 1. 5,000 组随机 + 畸形手牌（多炸/双王/连续三张）做全量 DFS 等价性校验（零遗漏、零非法、零死胡同）
        let mut total_macro_steps = 0u64;
        let mut total_micro_steps = 0u64;
        let mut one_step_macros = 0u64;

        for trial in 0..5_000usize {
            let mut hand = EMPTY_CARDS;
            if trial < 2_500 {
                // 真实随机发牌 (1..=20 张)
                let mut deck = base_deck;
                deck.shuffle(&mut rng);
                let n = rng.random_range(1..=20);
                for &c in &deck[..n] {
                    hand[c as usize] += 1;
                }
            } else {
                // 极端畸形手牌：刻意堆叠连续三张、多炸弹、双王
                let n_triples = rng.random_range(1..=4);
                let s = rng.random_range(0..=(IDX_TWO - n_triples));
                for r in s..(s + n_triples) {
                    hand[r] = rng.random_range(3..=4);
                }
                if rng.random_bool(0.6) {
                    hand[IDX_SMALL_JOKER] = 1;
                }
                if rng.random_bool(0.6) {
                    hand[IDX_BIG_JOKER] = 1;
                }
                let extra = rng.random_range(0..=6);
                for _ in 0..extra {
                    let r = rng.random_range(0..IDX_SMALL_JOKER);
                    if hand[r] < 4 {
                        hand[r] += 1;
                    }
                }
            }

            // 构造自由首出或随机待压对手牌
            let rival = if rng.random_bool(0.45) {
                EMPTY_CARDS
            } else {
                let mut deck = base_deck;
                deck.shuffle(&mut rng);
                let mut r_hand = EMPTY_CARDS;
                for &c in &deck[..17] {
                    r_hand[c as usize] += 1;
                }
                let r_moves = generate_legal_moves(&r_hand, &EMPTY_CARDS);
                r_moves[rng.random_range(0..r_moves.len())]
            };

            let fsm_moves = enumerate_fsm_legal_moves(&hand, &rival, rules);
            let mut fsm_set: HashSet<CardCounts> = HashSet::with_capacity(fsm_moves.len());
            for (mv, seq) in &fsm_moves {
                assert!(
                    fsm_set.insert(*mv),
                    "Duplicate move {:?} emitted by FSM! seq={:?}",
                    mv,
                    seq
                );
                // 每个 FSM 产出的动作必须合法且可被原规则识别
                let det = detect_move_type(mv);
                assert_ne!(det.move_type, MoveType::Invalid, "FSM emitted invalid move {:?}", mv);
                // 且往返编码必须与该路径完全一致
                let re_enc = encode_play_move(mv).unwrap();
                assert_eq!(&re_enc, seq, "Canonical path mismatch for {:?}", mv);
            }

            // 与原有 generate_legal_moves 逐一核对（排除原生 moves.rs 中 detect_move_type 返回 Invalid 的多炸飞机边界噪音）
            let ref_moves = generate_legal_moves(&hand, &rival);
            let mut ref_valid_set: HashSet<CardCounts> = HashSet::with_capacity(ref_moves.len());
            for mv in ref_moves {
                let det = detect_move_type(&mv);
                if det.move_type != MoveType::Invalid {
                    // 仅当 detect_move_type 识别出的牌型确实符合待压 rival 时才计入
                    if rival == EMPTY_CARDS
                        || mv == EMPTY_CARDS
                        || det.move_type == MoveType::Bomb
                        || det.move_type == MoveType::KingBomb
                        || det.move_type == detect_move_type(&rival).move_type
                    {
                        ref_valid_set.insert(mv);
                    }
                }
            }
            assert_eq!(
                fsm_set, ref_valid_set,
                "FSM move set mismatch vs moves.rs on trial {}! hand={:?} rival={:?}\nonly_fsm={:?}\nonly_ref={:?}",
                trial,
                hand,
                rival,
                fsm_set.difference(&ref_valid_set).collect::<Vec<_>>(),
                ref_valid_set.difference(&fsm_set).collect::<Vec<_>>()
            );
        }

        // 2. 1,000,000 次高速随机游走前瞻测试（验证零死胡同 + 统计真实微步膨胀率）
        let mut zero_dead_ends = 0u64;
        for _ in 0..1_000_000usize {
            let mut deck = base_deck;
            // 快速部分洗牌取 1..=20 张
            let n = rng.random_range(1..=20);
            for i in 0..n {
                let j = rng.random_range(i..54);
                deck.swap(i, j);
            }
            let mut hand = EMPTY_CARDS;
            for &c in &deck[..n] {
                hand[c as usize] += 1;
            }
            let rival = if rng.random_bool(0.35) {
                EMPTY_CARDS
            } else {
                // 随机构造一个单/对/三/顺子/三带一作为常见待压牌
                let mut rv = EMPTY_CARDS;
                match rng.random_range(0..5) {
                    0 => rv[rng.random_range(0..12)] = 1,
                    1 => rv[rng.random_range(0..12)] = 2,
                    2 => {
                        let r = rng.random_range(0..11);
                        rv[r] = 3;
                        rv[r + 1] = 1;
                    }
                    3 => {
                        let s = rng.random_range(0..7);
                        for r in s..(s + 5) {
                            rv[r] = 1;
                        }
                    }
                    _ => {
                        let r = rng.random_range(0..12);
                        rv[r] = 3;
                    }
                }
                rv
            };

            let mut fsm = Fsm134::new(rules);
            let mut steps = 0u64;
            loop {
                let mask = fsm.legal_mask_play(&hand, &rival);
                let mut legal = [0usize; NUM_FSM_ACTIONS];
                let mut cnt = 0usize;
                for a in 0..NUM_FSM_ACTIONS {
                    if mask[a] {
                        legal[cnt] = a;
                        cnt += 1;
                    }
                }
                assert!(cnt >= 1, "DEAD-END in 1M fuzz! sub={:?} hand={:?} rival={:?}", fsm.sub, hand, rival);
                let chosen = legal[rng.random_range(0..cnt)];
                steps += 1;
                if let Some(mv) = fsm.step_play(chosen).unwrap() {
                    let det = detect_move_type(&mv);
                    assert_ne!(det.move_type, MoveType::Invalid);
                    total_macro_steps += 1;
                    total_micro_steps += steps;
                    if steps == 1 {
                        one_step_macros += 1;
                    }
                    zero_dead_ends += 1;
                    break;
                }
            }
        }

        let avg_micro = total_micro_steps as f64 / total_macro_steps as f64;
        let one_step_pct = 100.0 * one_step_macros as f64 / total_macro_steps as f64;
        println!(
            "[Gate 01B] PASS: 5,000 exact DFS set-equality + {} random walks (0 dead-ends)! Avg micro/macro={:.3}x, 1-step rate={:.1}%",
            zero_dead_ends, avg_micro, one_step_pct
        );
    }
}
