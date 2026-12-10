//! 完整斗地主状态机：叫分 (0/1/2/3) -> 可选加倍 -> 出牌 -> 结算
//!
//! - `enable_double = false` + `ScoreMode::AlphaDou`：与 AlphaDou 官方 `game.py` 100% 字节级对齐
//! - `enable_double = true`：开启完整加倍流程（地主下家 -> 地主上家 -> 若任一农民加倍则地主可反加倍）

use rand::seq::SliceRandom;
use rand::Rng;

use crate::cards::{
    add_in_place, can_subtract, counts_to_env_vec, env_vec_to_counts, full_deck, subtract_in_place,
    total_cards, CardCounts, EMPTY_CARDS, NUM_RANKS,
};
use crate::moves::{detect_move_type, generate_legal_moves, is_bomb, MoveType};

/// 游戏所处阶段
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Bidding = 0,
    Doubling = 1,
    Playing = 2,
    Over = 3,
}

/// 出牌阶段角色（地主 = 0，地主下家 = 1，地主上家 = 2）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Landlord = 0,
    LandlordDown = 1,
    LandlordUp = 2,
}

impl Role {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Landlord => "landlord",
            Role::LandlordDown => "landlord_down",
            Role::LandlordUp => "landlord_up",
        }
    }

    #[inline]
    pub fn next(self) -> Role {
        match self {
            Role::Landlord => Role::LandlordDown,
            Role::LandlordDown => Role::LandlordUp,
            Role::LandlordUp => Role::Landlord,
        }
    }
}

/// 炸弹/春天倍率计分方式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ScoreMode {
    /// 完全对齐 AlphaDou game.py：k==0 => 1x；k>=1 => 2*k (线性翻倍)
    AlphaDou = 0,
    /// 经典欢乐斗地主/DouZero：2^k (指数翻倍，可设上限)
    Exponential = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct GameConfig {
    pub enable_double: bool,
    pub allow_super_double: bool,
    pub score_mode: ScoreMode,
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            enable_double: false,
            allow_super_double: false,
            score_mode: ScoreMode::AlphaDou,
        }
    }
}

/// 统一动作表示（覆盖叫分、加倍、出牌三个阶段）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// 叫分：0(不叫), 1, 2, 3
    Bid(u8),
    /// 加倍：0(不加倍 x1), 1(加倍 x2), 2(超级加倍 x4，需开启 allow_super_double)
    Double(u8),
    /// 出牌（全 0 表示 PASS）
    Play(CardCounts),
}

#[derive(Debug, Clone)]
pub struct DouDizhuGame {
    pub config: GameConfig,
    pub phase: Phase,

    // --- 座位与手牌 (按原始发牌座位 0=first, 1=second, 2=third 存储) ---
    pub seat_hands: [CardCounts; 3],
    pub three_landlord_cards_init: CardCounts,
    /// 地主尚未打出的底牌（对齐 AlphaDou：地主每打出一张底牌就从中移除）
    pub three_landlord_cards_rem: CardCounts,

    // --- 叫分阶段 ---
    /// 当前轮到叫分的座位 (0, 1, 2)
    pub bid_turn: usize,
    pub bid_step_count: u8,
    pub bid_info: [i8; 3], // -1 表示尚未叫分，0..3 表示已叫分数
    pub highest_bid: u8,
    pub is_draw: bool,

    // --- 角色映射 (叫分完成后确定) ---
    /// role_to_seat[Role as usize] = 原始座位 (0/1/2)
    pub role_to_seat: [usize; 3],
    /// seat_to_role[seat] = Role
    pub seat_to_role: [Role; 3],

    // --- 加倍阶段 ---
    /// 0 -> landlord_down 决策，1 -> landlord_up 决策，2 -> landlord 反加倍决策
    pub double_step: u8,
    /// 按 Role 索引存储个人倍率因子：1(不加倍), 2(加倍), 4(超级加倍)
    pub role_double_mult: [i32; 3],

    // --- 出牌阶段 ---
    pub current_role: Role,
    pub last_valid_move: CardCounts,
    pub last_valid_role: Role,
    pub consecutive_passes: u8,
    pub last_move_by_role: [CardCounts; 3],
    pub played_by_role: [CardCounts; 3],
    pub play_history: Vec<(Role, CardCounts)>,
    // --- HyperDou v5 显式过牌推理信号（100% 公开历史统计，仅对敌方出牌过牌触发）---
    /// 每个角色最近一次对「敌方出牌」选择 PASS 时面对的待压牌面（用于空间 Void 推理）
    pub pass_last_rival_by_role: [CardCounts; 3],
    /// 每个角色曾在敌方单张/对子/三张上 PASS 过的最低点数 (0..14, 99 表示从未对敌过该牌型)
    pub pass_min_single: [i8; 3],
    pub pass_min_pair: [i8; 3],
    pub pass_min_triple: [i8; 3],
    pub pass_count_by_role: [u8; 3],
    /// 本局是否属于固定地主随机发牌模式（无叫分加倍阶段）
    pub is_fixed_landlord_game: bool,

    // --- 倍率与结算 ---
    pub bomb_num: u32,
    pub role_bomb_num: [u32; 3],
    pub spring: bool,
    pub spring_count_landlord: u32,
    pub spring_count_farmer: u32,
    pub step_count: u32,

    /// 胜方：None(未结束或流局), Some(true)=地主胜, Some(false)=农民胜
    pub landlord_won: Option<bool>,
    /// 最终得分（按原始座位 0/1/2）
    pub seat_scores: [f32; 3],
    /// 最终得分（按角色 landlord/down/up）
    pub role_scores: [f32; 3],
}

impl DouDizhuGame {
    pub fn new(config: GameConfig) -> Self {
        Self {
            config,
            phase: Phase::Over,
            seat_hands: [EMPTY_CARDS; 3],
            three_landlord_cards_init: EMPTY_CARDS,
            three_landlord_cards_rem: EMPTY_CARDS,
            bid_turn: 0,
            bid_step_count: 0,
            bid_info: [-1, -1, -1],
            highest_bid: 0,
            is_draw: false,
            role_to_seat: [0, 1, 2],
            seat_to_role: [Role::Landlord, Role::LandlordDown, Role::LandlordUp],
            double_step: 0,
            role_double_mult: [1, 1, 1],
            current_role: Role::Landlord,
            last_valid_move: EMPTY_CARDS,
            last_valid_role: Role::Landlord,
            consecutive_passes: 0,
            last_move_by_role: [EMPTY_CARDS; 3],
            played_by_role: [EMPTY_CARDS; 3],
            play_history: Vec::with_capacity(64),
            pass_last_rival_by_role: [EMPTY_CARDS; 3],
            pass_min_single: [99; 3],
            pass_min_pair: [99; 3],
            pass_min_triple: [99; 3],
            pass_count_by_role: [0; 3],
            is_fixed_landlord_game: false,
            bomb_num: 0,
            role_bomb_num: [0; 3],
            spring: true,
            spring_count_landlord: 0,
            spring_count_farmer: 0,
            step_count: 0,
            landlord_won: None,
            seat_scores: [0.0; 3],
            role_scores: [0.0; 3],
        }
    }

    /// 随机洗牌发牌并重置对局
    pub fn reset_random<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let mut deck = full_deck();
        deck.shuffle(rng);

        let mut hands = [EMPTY_CARDS; 3];
        for i in 0..17 {
            hands[0][deck[i] as usize] += 1;
            hands[1][deck[17 + i] as usize] += 1;
            hands[2][deck[34 + i] as usize] += 1;
        }
        let mut bottom = EMPTY_CARDS;
        for i in 51..54 {
            bottom[deck[i] as usize] += 1;
        }
        self.reset_with_hands(hands, bottom);
    }

    /// 固定地主随机发牌重置（直接进入出牌阶段，严格对齐 PerfectDou / DouZero / AlphaDou 出牌镜像基准分布）
    pub fn reset_fixed_landlord<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        self.reset_random(rng);
        self.is_fixed_landlord_game = true;
        // 座位 0 直接执地主，3 分底分，无加倍（保持与三方镜像基线一致）
        self.bid_info = [3, -1, -1];
        self.bid_step_count = 1;
        self.highest_bid = 3;
        self.role_to_seat = [0, 1, 2];
        self.seat_to_role = [Role::Landlord, Role::LandlordDown, Role::LandlordUp];
        add_in_place(&mut self.seat_hands[0], &self.three_landlord_cards_init);
        self.role_double_mult = [1, 1, 1];
        self.phase = Phase::Playing;
        self.current_role = Role::Landlord;
    }

    /// 用指定手牌和底牌初始化（用于与 AlphaDou 精确对拍或单元测试）
    pub fn reset_with_hands(&mut self, hands: [CardCounts; 3], bottom: CardCounts) {
        self.phase = Phase::Bidding;
        self.seat_hands = hands;
        self.three_landlord_cards_init = bottom;
        self.three_landlord_cards_rem = bottom;

        self.bid_turn = 0;
        self.bid_step_count = 0;
        self.bid_info = [-1, -1, -1];
        self.highest_bid = 0;
        self.is_draw = false;

        self.role_to_seat = [0, 1, 2];
        self.seat_to_role = [Role::Landlord, Role::LandlordDown, Role::LandlordUp];

        self.double_step = 0;
        self.role_double_mult = [1, 1, 1];

        self.current_role = Role::Landlord;
        self.last_valid_move = EMPTY_CARDS;
        self.last_valid_role = Role::Landlord;
        self.consecutive_passes = 0;
        self.last_move_by_role = [EMPTY_CARDS; 3];
        self.played_by_role = [EMPTY_CARDS; 3];
        self.play_history.clear();
        self.pass_last_rival_by_role = [EMPTY_CARDS; 3];
        self.pass_min_single = [99; 3];
        self.pass_min_pair = [99; 3];
        self.pass_min_triple = [99; 3];
        self.pass_count_by_role = [0; 3];
        self.is_fixed_landlord_game = false;

        self.bomb_num = 0;
        self.role_bomb_num = [0; 3];
        self.spring = true;
        self.spring_count_landlord = 0;
        self.spring_count_farmer = 0;
        self.step_count = 0;

        self.landlord_won = None;
        self.seat_scores = [0.0; 3];
        self.role_scores = [0.0; 3];
    }

    /// 用 AlphaDou 点数列表初始化
    pub fn reset_with_env_cards(
        &mut self,
        first: &[u8],
        second: &[u8],
        third: &[u8],
        bottom: &[u8],
    ) -> Result<(), String> {
        let h0 = env_vec_to_counts(first)?;
        let h1 = env_vec_to_counts(second)?;
        let h2 = env_vec_to_counts(third)?;
        let b = env_vec_to_counts(bottom)?;

        // 校验 54 张牌完整无缺
        let mut total = EMPTY_CARDS;
        add_in_place(&mut total, &h0);
        add_in_place(&mut total, &h1);
        add_in_place(&mut total, &h2);
        add_in_place(&mut total, &b);
        for i in 0..NUM_RANKS {
            let expected = if i >= 13 { 1 } else { 4 };
            if total[i] != expected {
                return Err(format!(
                    "Invalid 54-card deck: rank idx {} has count {}, expected {}",
                    i, total[i], expected
                ));
            }
        }
        self.reset_with_hands([h0, h1, h2], b);
        Ok(())
    }

    /// 当前需要做决策的原始座位 (0/1/2)
    #[inline]
    pub fn acting_seat(&self) -> usize {
        match self.phase {
            Phase::Bidding => self.bid_turn,
            Phase::Doubling => {
                let role = self.doubling_role();
                self.role_to_seat[role as usize]
            }
            Phase::Playing => self.role_to_seat[self.current_role as usize],
            Phase::Over => 0,
        }
    }

    /// 加倍阶段当前决策角色
    #[inline]
    pub fn doubling_role(&self) -> Role {
        match self.double_step {
            0 => Role::LandlordDown,
            1 => Role::LandlordUp,
            _ => Role::Landlord,
        }
    }

    /// 当前需要压制的上家有效出牌（若自由出牌则返回全 0）
    #[inline]
    pub fn rival_move(&self) -> CardCounts {
        if self.play_history.is_empty() || self.consecutive_passes >= 2 {
            EMPTY_CARDS
        } else {
            self.last_valid_move
        }
    }

    /// 获取当前阶段所有合法动作
    pub fn legal_actions(&self) -> Vec<Action> {
        match self.phase {
            Phase::Bidding => {
                let mut acts = Vec::with_capacity(4);
                acts.push(Action::Bid(0));
                for b in (self.highest_bid + 1)..=3 {
                    acts.push(Action::Bid(b));
                }
                acts
            }
            Phase::Doubling => {
                if self.config.allow_super_double {
                    vec![Action::Double(0), Action::Double(1), Action::Double(2)]
                } else {
                    vec![Action::Double(0), Action::Double(1)]
                }
            }
            Phase::Playing => {
                let seat = self.role_to_seat[self.current_role as usize];
                let rival = self.rival_move();
                generate_legal_moves(&self.seat_hands[seat], &rival)
                    .into_iter()
                    .map(Action::Play)
                    .collect()
            }
            Phase::Over => Vec::new(),
        }
    }

    /// 执行一步叫分动作
    pub fn step_bid(&mut self, bid: u8) -> Result<(), String> {
        if self.phase != Phase::Bidding {
            return Err(format!("Not in Bidding phase (current: {:?})", self.phase));
        }
        if bid > 3 || (bid > 0 && bid <= self.highest_bid) {
            return Err(format!(
                "Illegal bid {} when highest_bid={}",
                bid, self.highest_bid
            ));
        }

        self.bid_info[self.bid_step_count as usize] = bid as i8;
        self.bid_step_count += 1;
        if bid > 0 {
            self.highest_bid = bid;
        }

        let bid_over = self.highest_bid == 3 || self.bid_step_count == 3;
        if !bid_over {
            self.bid_turn += 1;
            return Ok(());
        }

        // 流局判断：三家都不叫
        if self.bid_info == [0, 0, 0] {
            self.is_draw = true;
            self.phase = Phase::Over;
            self.landlord_won = None;
            self.seat_scores = [0.0; 3];
            self.role_scores = [0.0; 3];
            return Ok(());
        }

        // 确定地主座位（取最高叫分者，同分取先叫者，实际上严格递增不会同分）
        let mut landlord_seat = 0usize;
        let mut best = self.bid_info[0];
        for s in 1..3 {
            if self.bid_info[s] > best {
                best = self.bid_info[s];
                landlord_seat = s;
            }
        }
        let down_seat = (landlord_seat + 1) % 3;
        let up_seat = (landlord_seat + 2) % 3;

        self.role_to_seat[Role::Landlord as usize] = landlord_seat;
        self.role_to_seat[Role::LandlordDown as usize] = down_seat;
        self.role_to_seat[Role::LandlordUp as usize] = up_seat;

        self.seat_to_role[landlord_seat] = Role::Landlord;
        self.seat_to_role[down_seat] = Role::LandlordDown;
        self.seat_to_role[up_seat] = Role::LandlordUp;

        // 3 张底牌发给地主
        add_in_place(&mut self.seat_hands[landlord_seat], &self.three_landlord_cards_init);

        if self.config.enable_double {
            self.phase = Phase::Doubling;
            self.double_step = 0;
        } else {
            self.phase = Phase::Playing;
            self.current_role = Role::Landlord;
        }
        Ok(())
    }

    /// 执行一步加倍动作：0=不加倍(x1), 1=加倍(x2), 2=超级加倍(x4)
    pub fn step_double(&mut self, choice: u8) -> Result<(), String> {
        if self.phase != Phase::Doubling {
            return Err(format!("Not in Doubling phase (current: {:?})", self.phase));
        }
        let max_choice = if self.config.allow_super_double { 2 } else { 1 };
        if choice > max_choice {
            return Err(format!("Illegal double choice {}", choice));
        }

        let mult = match choice {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => unreachable!(),
        };
        let role = self.doubling_role();
        self.role_double_mult[role as usize] = mult;
        self.double_step += 1;

        match self.double_step {
            1 => {
                // 等待 landlord_up 决策
            }
            2 => {
                // 若两位农民均未加倍，则地主无需反加倍，直接进入出牌阶段
                let any_farmer_doubled = self.role_double_mult[Role::LandlordDown as usize] > 1
                    || self.role_double_mult[Role::LandlordUp as usize] > 1;
                if !any_farmer_doubled {
                    self.phase = Phase::Playing;
                    self.current_role = Role::Landlord;
                }
            }
            _ => {
                // 地主反加倍完成，进入出牌阶段
                self.phase = Phase::Playing;
                self.current_role = Role::Landlord;
            }
        }
        Ok(())
    }

    /// 执行一步出牌动作（要求为合法动作）
    pub fn step_play(&mut self, mv: CardCounts) -> Result<(), String> {
        if self.phase != Phase::Playing {
            return Err(format!("Not in Playing phase (current: {:?})", self.phase));
        }
        let role = self.current_role;
        let seat = self.role_to_seat[role as usize];
        let is_pass = total_cards(&mv) == 0;

        if is_pass {
            let rival_now = self.rival_move();
            if rival_now == EMPTY_CARDS {
                return Err("Cannot PASS on free lead".to_string());
            }
            let ridx = role as usize;
            self.pass_count_by_role[ridx] = self.pass_count_by_role[ridx].saturating_add(1);
            // 仅当面对敌方牌面选择 PASS 时更新 Void 信号（过滤农民让队友牌的误报！）
            let is_enemy_rival =
                role == Role::Landlord || self.last_valid_role == Role::Landlord;
            if is_enemy_rival {
                self.pass_last_rival_by_role[ridx] = rival_now;
                let det = detect_move_type(&rival_now);
                let rk = det.rank as i8;
                match det.move_type {
                    MoveType::Single => {
                        if rk < self.pass_min_single[ridx] {
                            self.pass_min_single[ridx] = rk;
                        }
                    }
                    MoveType::Pair => {
                        if rk < self.pass_min_pair[ridx] {
                            self.pass_min_pair[ridx] = rk;
                        }
                    }
                    MoveType::Triple | MoveType::Triple1 | MoveType::Triple2 => {
                        if rk < self.pass_min_triple[ridx] {
                            self.pass_min_triple[ridx] = rk;
                        }
                    }
                    _ => {}
                }
            }
            self.consecutive_passes += 1;
        } else {
            if !can_subtract(&self.seat_hands[seat], &mv) {
                return Err("Move uses cards not in hand".to_string());
            }
            subtract_in_place(&mut self.seat_hands[seat], &mv);
            add_in_place(&mut self.played_by_role[role as usize], &mv);

            self.last_valid_move = mv;
            self.last_valid_role = role;
            self.consecutive_passes = 0;

            if is_bomb(&mv) {
                self.bomb_num += 1;
                self.role_bomb_num[role as usize] += 1;
            }

            if role == Role::Landlord {
                self.spring_count_landlord += 1;
                // 对齐 AlphaDou：地主每打出底牌中的牌，从剩余底牌中扣除
                for i in 0..NUM_RANKS {
                    if mv[i] > 0 && self.three_landlord_cards_rem[i] > 0 {
                        let rem = self.three_landlord_cards_rem[i].min(mv[i]);
                        self.three_landlord_cards_rem[i] -= rem;
                    }
                }
            } else {
                self.spring_count_farmer += 1;
            }
        }

        self.step_count += 1;
        self.last_move_by_role[role as usize] = mv;
        self.play_history.push((role, mv));

        // 春天 / 反春天判定（对齐 AlphaDou judge_spring）
        if self.spring_count_farmer > 0 && self.spring_count_landlord > 1 {
            self.spring = false;
        }

        // 胜负判定
        if total_cards(&self.seat_hands[seat]) == 0 {
            self.phase = Phase::Over;
            let ll_won = role == Role::Landlord;
            self.landlord_won = Some(ll_won);
            self.compute_scores(ll_won);
        } else {
            self.current_role = role.next();
        }
        Ok(())
    }

    /// 统一 step 入口
    pub fn step(&mut self, action: Action) -> Result<(), String> {
        match action {
            Action::Bid(b) => self.step_bid(b),
            Action::Double(d) => self.step_double(d),
            Action::Play(mv) => self.step_play(mv),
        }
    }

    fn compute_scores(&mut self, landlord_won: bool) {
        let k = self.bomb_num + if self.spring { 1 } else { 0 };
        let bomb_spring_mult: f32 = match self.config.score_mode {
            ScoreMode::AlphaDou => {
                if k == 0 {
                    1.0
                } else {
                    (2 * k) as f32
                }
            }
            ScoreMode::Exponential => (1u64 << k.min(20)) as f32,
        };

        let bid_base = self.highest_bid as f32;
        let ll_double = self.role_double_mult[Role::Landlord as usize] as f32;
        let down_double = self.role_double_mult[Role::LandlordDown as usize] as f32;
        let up_double = self.role_double_mult[Role::LandlordUp as usize] as f32;

        // 每个农民的独立倍率 = 底分 * 炸弹春天倍率 * 农民个人加倍 * 地主反加倍
        let down_stake = bid_base * bomb_spring_mult * down_double * ll_double;
        let up_stake = bid_base * bomb_spring_mult * up_double * ll_double;

        let sign = if landlord_won { 1.0 } else { -1.0 };
        let down_score = -sign * down_stake;
        let up_score = -sign * up_stake;
        let ll_score = -(down_score + up_score); // 严格零和

        self.role_scores[Role::Landlord as usize] = ll_score;
        self.role_scores[Role::LandlordDown as usize] = down_score;
        self.role_scores[Role::LandlordUp as usize] = up_score;

        for r in 0..3 {
            let seat = self.role_to_seat[r];
            self.seat_scores[seat] = self.role_scores[r];
        }
    }

    /// 导出某角色当前手牌的 AlphaDou 点数列表
    pub fn role_hand_env(&self, role: Role) -> Vec<u8> {
        counts_to_env_vec(&self.seat_hands[self.role_to_seat[role as usize]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn test_random_games_invariants_alphadou() {
        let mut rng = SmallRng::seed_from_u64(42);
        let mut game = DouDizhuGame::new(GameConfig::default());

        for _ in 0..500 {
            game.reset_random(&mut rng);
            let mut guard = 0;
            while game.phase != Phase::Over {
                let actions = game.legal_actions();
                assert!(!actions.is_empty());
                let idx = rng.random_range(0..actions.len());
                game.step(actions[idx]).unwrap();

                // 不变量检查：54 张牌守恒
                let mut sum = EMPTY_CARDS;
                for s in 0..3 {
                    add_in_place(&mut sum, &game.seat_hands[s]);
                    add_in_place(&mut sum, &game.played_by_role[s]);
                }
                if game.phase == Phase::Bidding || game.is_draw {
                    add_in_place(&mut sum, &game.three_landlord_cards_init);
                }
                for r in 0..NUM_RANKS {
                    let expected = if r >= 13 { 1 } else { 4 };
                    assert_eq!(sum[r], expected);
                }

                guard += 1;
                assert!(guard < 300, "Game did not terminate");
            }
            // 零和检查
            let total_score: f32 = game.seat_scores.iter().sum();
            assert!((total_score).abs() < 1e-5);
        }
    }

    #[test]
    fn test_random_games_with_doubling() {
        let mut rng = SmallRng::seed_from_u64(2026);
        let cfg = GameConfig {
            enable_double: true,
            allow_super_double: true,
            score_mode: ScoreMode::Exponential,
        };
        let mut game = DouDizhuGame::new(cfg);
        let mut doubled_games = 0;

        for _ in 0..500 {
            game.reset_random(&mut rng);
            while game.phase != Phase::Over {
                let actions = game.legal_actions();
                let idx = rng.random_range(0..actions.len());
                game.step(actions[idx]).unwrap();
            }
            if game.role_double_mult.iter().any(|&m| m > 1) {
                doubled_games += 1;
            }
            let total_score: f32 = game.seat_scores.iter().sum();
            assert!((total_score).abs() < 1e-5);
        }
        assert!(doubled_games > 100);
    }
}
