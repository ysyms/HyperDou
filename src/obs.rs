//! 高速特征编码模块：将 DouDizhuGame 状态与候选动作直接打包为连续 f32 数组
//!
//! 维度约定：
//! - 牌面平面 planes:  8 * 60 = 480 (可 reshape 为 [32, 15] 供 1D-ResNet 使用)
//! - 标量特征 scalars: 24
//! - 历史序列 history: 12 * 63 = 756 ([12, 63] 供 Transformer 编码)
//! - 上帝视角 oracle:  2 * 60 = 120 (下家/上家真实明牌，仅训练时给 Critic)
//! - 算牌标签 belief:  2 * 15 = 30  (下家/上家真实剩余牌张数归一化)
//! - 候选动作 act:     64           (60 维牌面 + 4 维阶段/元信息)

use crate::cards::{
    add_in_place, counts_to_plane60, total_cards, CardCounts, EMPTY_CARDS, IDX_SMALL_JOKER,
    NUM_RANKS,
};
use crate::game::{Action, DouDizhuGame, Phase, Role};
use crate::moves::detect_move_type;

pub const OBS_PLANES_DIM: usize = 8 * 60; // 480 (32 x 15)
pub const OBS_V5_EXTRA_PLANES_DIM: usize = 12 * 15; // 180 (12 x 15: 敌方过牌平面 + Void 掩码)
pub const OBS_V5_PLANES_DIM: usize = OBS_PLANES_DIM + OBS_V5_EXTRA_PLANES_DIM; // 660 (44 x 15)
pub const OBS_SCALAR_DIM: usize = 84; // 前 24 维兼容 v2 + 后 60 维三家精确剩余张数 One-Hot (报单/报双瞬间触发)
pub const OBS_V5_EXTRA_SCALAR_DIM: usize = 24; // 手牌结构拆解 + 过牌信号 + 未见炸弹/控制牌统计
pub const OBS_V5_SCALAR_DIM: usize = OBS_SCALAR_DIM + OBS_V5_EXTRA_SCALAR_DIM; // 108
pub const HIST_LEN: usize = 30; // 最近 30 步（10 完整回合，左侧补零，尾部 12 步完全兼容 v2！）
pub const HIST_STEP_DIM: usize = 63; // 60 + 3
pub const OBS_HIST_DIM: usize = HIST_LEN * HIST_STEP_DIM; // 1890
pub const OBS_ORACLE_DIM: usize = 2 * 60; // 120
pub const OBS_BELIEF_DIM: usize = 2 * 15; // 30
pub const ACT_FEAT_DIM: usize = 92; // 60 牌面 + 4 阶段 + 14 牌型 + 2 (主牌, 链长) + 12 出牌后剩余手牌结构特征

#[inline]
fn write_plane(counts: &CardCounts, out: &mut Vec<f32>) {
    let p = counts_to_plane60(counts);
    out.extend_from_slice(&p);
}

#[inline]
fn write_belief_counts(counts: &CardCounts, out: &mut Vec<f32>) {
    for r in 0..NUM_RANKS {
        let denom = if r >= IDX_SMALL_JOKER { 1.0 } else { 4.0 };
        out.push(counts[r] as f32 / denom);
    }
}

/// 将单桌当前状态写入各个连续 buffer
pub fn encode_game_state(
    game: &DouDizhuGame,
    planes_out: &mut Vec<f32>,
    scalars_out: &mut Vec<f32>,
    hist_out: &mut Vec<f32>,
    oracle_out: &mut Vec<f32>,
    belief_out: &mut Vec<f32>,
) {
    let seat = game.acting_seat();
    let next_seat = (seat + 1) % 3;
    let prev_seat = (seat + 2) % 3;

    let my_hand = &game.seat_hands[seat];
    let next_hand = &game.seat_hands[next_seat];
    let prev_hand = &game.seat_hands[prev_seat];

    let mut unseen = EMPTY_CARDS;
    add_in_place(&mut unseen, next_hand);
    add_in_place(&mut unseen, prev_hand);

    let show_bottom = game.phase != Phase::Bidding && !game.is_draw;
    let rival = if game.phase == Phase::Playing {
        game.rival_move()
    } else {
        EMPTY_CARDS
    };

    // 1. 8 个 4x15 平面 (480 floats)
    write_plane(my_hand, planes_out);
    write_plane(&unseen, planes_out);
    if show_bottom {
        write_plane(&game.three_landlord_cards_init, planes_out);
        write_plane(&game.three_landlord_cards_rem, planes_out);
    } else {
        planes_out.resize(planes_out.len() + 120, 0.0);
    }
    write_plane(&rival, planes_out);
    write_plane(&game.played_by_role[Role::Landlord as usize], planes_out);
    write_plane(&game.played_by_role[Role::LandlordDown as usize], planes_out);
    write_plane(&game.played_by_role[Role::LandlordUp as usize], planes_out);

    // 2. 24 维标量特征
    let mut sc = [0.0f32; OBS_SCALAR_DIM];
    match game.phase {
        Phase::Bidding => sc[0] = 1.0,
        Phase::Doubling => sc[1] = 1.0,
        Phase::Playing => sc[2] = 1.0,
        Phase::Over => {}
    }
    if show_bottom {
        let role = game.seat_to_role[seat];
        sc[3 + role as usize] = 1.0;
    }
    sc[6 + seat] = 1.0;
    sc[9] = total_cards(my_hand) as f32 / 20.0;
    sc[10] = total_cards(next_hand) as f32 / 20.0;
    sc[11] = total_cards(prev_hand) as f32 / 20.0;
    sc[12] = game.bid_info[0] as f32 / 3.0;
    sc[13] = game.bid_info[1] as f32 / 3.0;
    sc[14] = game.bid_info[2] as f32 / 3.0;
    sc[15] = game.highest_bid as f32 / 3.0;
    sc[16] = game.role_double_mult[0] as f32 / 4.0;
    sc[17] = game.role_double_mult[1] as f32 / 4.0;
    sc[18] = game.role_double_mult[2] as f32 / 4.0;
    sc[19] = (game.bomb_num as f32 / 6.0).min(2.0);
    sc[20] = if game.spring { 1.0 } else { 0.0 };
    sc[21] = if game.phase == Phase::Playing && rival == EMPTY_CARDS {
        1.0
    } else {
        0.0
    };
    if game.phase == Phase::Playing && rival != EMPTY_CARDS {
        let my_role = game.current_role;
        let is_teammate = my_role != Role::Landlord && game.last_valid_role != Role::Landlord;
        sc[22] = if is_teammate { 1.0 } else { 0.0 };
    }
    sc[23] = (game.step_count as f32 / 60.0).min(2.0);
    // 24..84: 三家精确剩余手牌张数 One-Hot（1..=20 分别映射到 0..19），瞬间点亮「报单/报双/三张」悬崖信号！
    let my_cnt = total_cards(my_hand) as usize;
    let next_cnt = total_cards(next_hand) as usize;
    let prev_cnt = total_cards(prev_hand) as usize;
    if (1..=20).contains(&my_cnt) {
        sc[24 + my_cnt - 1] = 1.0;
    }
    if (1..=20).contains(&next_cnt) {
        sc[44 + next_cnt - 1] = 1.0;
    }
    if (1..=20).contains(&prev_cnt) {
        sc[64 + prev_cnt - 1] = 1.0;
    }
    scalars_out.extend_from_slice(&sc);

    // 3. 最近 12 步出牌历史 (12 * 63 = 756 floats，不足 12 步左侧补零)
    let hlen = game.play_history.len();
    let pad = HIST_LEN.saturating_sub(hlen);
    if pad > 0 {
        hist_out.resize(hist_out.len() + pad * HIST_STEP_DIM, 0.0);
    }
    let start = hlen.saturating_sub(HIST_LEN);
    for &(role, ref mv) in &game.play_history[start..] {
        write_plane(mv, hist_out);
        let mut rvec = [0.0f32; 3];
        rvec[role as usize] = 1.0;
        hist_out.extend_from_slice(&rvec);
    }

    // 4. 上帝视角明牌 (下家 60 + 上家 60)
    write_plane(next_hand, oracle_out);
    write_plane(prev_hand, oracle_out);

    // 5. 算牌真实标签 (下家 15 + 上家 15)
    write_belief_counts(next_hand, belief_out);
    write_belief_counts(prev_hand, belief_out);
}

/// 快速原生 Rust 手牌结构拆解（无需任何外部 .so，~50ns 估算最小出完手数、孤单牌、顺子/连对潜力与控制力）
#[inline]
pub fn estimate_hand_structure(hand: &CardCounts) -> [f32; 8] {
    let mut c = *hand;
    let mut turns: i32 = 0;

    // 1. 火箭
    let has_rocket = c[13] == 1 && c[14] == 1;
    let mut bomb_cnt: u8 = 0;
    if has_rocket {
        bomb_cnt += 1;
        turns += 1;
        c[13] = 0;
        c[14] = 0;
    }

    // 2. 四张炸弹
    for r in 0..13 {
        if c[r] == 4 {
            bomb_cnt += 1;
            turns += 1;
            c[r] = 0;
        }
    }

    // 3. 最长顺子与最长连对扫描（3..A，不含 2 和王）
    let mut longest_straight: u8 = 0;
    let mut cur_s: u8 = 0;
    let mut longest_pair_chain: u8 = 0;
    let mut cur_p: u8 = 0;
    for r in 0..12 {
        if c[r] >= 1 {
            cur_s += 1;
            if cur_s > longest_straight {
                longest_straight = cur_s;
            }
        } else {
            cur_s = 0;
        }
        if c[r] >= 2 {
            cur_p += 1;
            if cur_p > longest_pair_chain {
                longest_pair_chain = cur_p;
            }
        } else {
            cur_p = 0;
        }
    }

    // 4. 贪心抽取 >=5 张顺子（优先削减散牌）
    loop {
        let mut best_start = 0usize;
        let mut best_len = 0usize;
        let mut s = 0usize;
        while s < 12 {
            if c[s] >= 1 {
                let mut e = s;
                while e < 12 && c[e] >= 1 {
                    e += 1;
                }
                if e - s >= 5 && e - s > best_len {
                    best_len = e - s;
                    best_start = s;
                }
                s = e;
            } else {
                s += 1;
            }
        }
        if best_len >= 5 {
            for r in best_start..(best_start + best_len) {
                c[r] -= 1;
            }
            turns += 1;
        } else {
            break;
        }
    }

    // 5. 贪心抽取 >=3 对连对
    loop {
        let mut best_start = 0usize;
        let mut best_len = 0usize;
        let mut s = 0usize;
        while s < 12 {
            if c[s] >= 2 {
                let mut e = s;
                while e < 12 && c[e] >= 2 {
                    e += 1;
                }
                if e - s >= 3 && e - s > best_len {
                    best_len = e - s;
                    best_start = s;
                }
                s = e;
            } else {
                s += 1;
            }
        }
        if best_len >= 3 {
            for r in best_start..(best_start + best_len) {
                c[r] -= 2;
            }
            turns += 1;
        } else {
            break;
        }
    }

    // 6. 剩余三张 / 对子 / 单张（三张可带一单或一对抵消 1 手）
    let mut triples: i32 = 0;
    let mut pairs: i32 = 0;
    let mut singles: i32 = 0;
    for r in 0..NUM_RANKS {
        match c[r] {
            3 => triples += 1,
            2 => pairs += 1,
            1 => singles += 1,
            _ => {}
        }
    }
    let wings = triples.min(singles + pairs);
    let rem_singles = (singles - triples).max(0);
    turns += triples + (singles + pairs - wings).max(0);

    // 7. 原始手牌控制张力（王、2、A）
    let control_power =
        hand[14] as f32 * 2.0 + hand[13] as f32 * 1.6 + hand[12] as f32 * 1.1 + hand[11] as f32 * 0.4;

    [
        (turns as f32 / 12.0).min(2.0),
        (rem_singles as f32 / 10.0).min(1.5),
        (control_power / 8.0).min(2.0),
        (bomb_cnt as f32 / 4.0).min(1.5),
        longest_straight as f32 / 12.0,
        longest_pair_chain as f32 / 10.0,
        (triples as f32 / 5.0).min(1.5),
        if has_rocket { 1.0 } else { 0.0 },
    ]
}

/// HyperDou v5 扩展特征写入（零分配直写切片）：
/// - `extra_planes_out`: 12 × 15 = 180 floats（下家/上家最近对敌 PASS 牌面 + 单张/对子 Void 掩码）
/// - `extra_scalars_out`: 24 floats（原生 Rust 手牌拆解 + 敌方过牌信号 + 未见炸弹/大牌统计）
#[inline]
pub fn encode_v5_extra_into(
    game: &DouDizhuGame,
    extra_planes: &mut [f32],
    extra_scalars: &mut [f32],
) {
    debug_assert_eq!(extra_planes.len(), OBS_V5_EXTRA_PLANES_DIM);
    debug_assert_eq!(extra_scalars.len(), OBS_V5_EXTRA_SCALAR_DIM);
    extra_planes.fill(0.0);
    extra_scalars.fill(0.0);

    let seat = game.acting_seat();
    let next_seat = (seat + 1) % 3;
    let prev_seat = (seat + 2) % 3;
    let my_hand = &game.seat_hands[seat];
    let mut unseen = EMPTY_CARDS;
    add_in_place(&mut unseen, &game.seat_hands[next_seat]);
    add_in_place(&mut unseen, &game.seat_hands[prev_seat]);

    let show_roles = game.phase != Phase::Bidding && !game.is_draw;
    let (my_r, next_r, prev_r) = if show_roles {
        let mr = game.seat_to_role[seat] as usize;
        let nr = game.seat_to_role[next_seat] as usize;
        let pr = game.seat_to_role[prev_seat] as usize;
        (mr, nr, pr)
    } else {
        (0, 1, 2)
    };

    if show_roles {
        // 0..60: 下家最近一次对敌 PASS 的待压牌面 (4x15)
        let p_next = counts_to_plane60(&game.pass_last_rival_by_role[next_r]);
        extra_planes[0..60].copy_from_slice(&p_next);
        // 60..120: 上家最近一次对敌 PASS 的待压牌面 (4x15)
        let p_prev = counts_to_plane60(&game.pass_last_rival_by_role[prev_r]);
        extra_planes[60..120].copy_from_slice(&p_prev);

        // 120..135: 下家单张 Void 掩码 (凡大于 pass_min_single[next_r] 的点数标 1.0)
        let n_ms = game.pass_min_single[next_r];
        if (0..15).contains(&n_ms) {
            for r in ((n_ms as usize) + 1)..NUM_RANKS {
                extra_planes[120 + r] = 1.0;
            }
        }
        // 135..150: 上家单张 Void 掩码
        let p_ms = game.pass_min_single[prev_r];
        if (0..15).contains(&p_ms) {
            for r in ((p_ms as usize) + 1)..NUM_RANKS {
                extra_planes[135 + r] = 1.0;
            }
        }
        // 150..165: 下家对子 Void 掩码 (点数 0..12 中大于 pass_min_pair[next_r])
        let n_mp = game.pass_min_pair[next_r];
        if (0..13).contains(&n_mp) {
            for r in ((n_mp as usize) + 1)..13 {
                extra_planes[150 + r] = 1.0;
            }
        }
        // 165..180: 上家对子 Void 掩码
        let p_mp = game.pass_min_pair[prev_r];
        if (0..13).contains(&p_mp) {
            for r in ((p_mp as usize) + 1)..13 {
                extra_planes[165 + r] = 1.0;
            }
        }
    }

    // 0..8: 手牌结构拆解特征
    let hs = estimate_hand_structure(my_hand);
    extra_scalars[0..8].copy_from_slice(&hs);

    // 8: 是否为固定地主随机发牌局
    extra_scalars[8] = if game.is_fixed_landlord_game { 1.0 } else { 0.0 };

    // 9..15: 下家/上家敌方过牌阈值归一化
    if show_roles {
        let norm_rank = |v: i8| -> f32 {
            if (0..15).contains(&v) {
                (v as f32 + 1.0) / 15.0
            } else {
                0.0
            }
        };
        extra_scalars[9] = norm_rank(game.pass_min_single[next_r]);
        extra_scalars[10] = norm_rank(game.pass_min_single[prev_r]);
        extra_scalars[11] = norm_rank(game.pass_min_pair[next_r]);
        extra_scalars[12] = norm_rank(game.pass_min_pair[prev_r]);
        extra_scalars[13] = norm_rank(game.pass_min_triple[next_r]);
        extra_scalars[14] = norm_rank(game.pass_min_triple[prev_r]);

        // 15..18: 三家累计过牌次数
        extra_scalars[15] = (game.pass_count_by_role[my_r] as f32 / 15.0).min(1.5);
        extra_scalars[16] = (game.pass_count_by_role[next_r] as f32 / 15.0).min(1.5);
        extra_scalars[17] = (game.pass_count_by_role[prev_r] as f32 / 15.0).min(1.5);

        // 18..20: 已出炸弹数 (自己 / 外部两家)
        extra_scalars[18] = (game.role_bomb_num[my_r] as f32 / 3.0).min(1.5);
        extra_scalars[19] =
            ((game.role_bomb_num[next_r] + game.role_bomb_num[prev_r]) as f32 / 4.0).min(1.5);
    }

    // 20..24: 外部暗牌危险度统计（潜在四张炸弹数、外部火箭、外部 2 数量、外部王数量）
    let mut unseen_fours = 0u8;
    for r in 0..13 {
        if unseen[r] == 4 {
            unseen_fours += 1;
        }
    }
    let unseen_rocket = if unseen[13] == 1 && unseen[14] == 1 { 1.0 } else { 0.0 };
    extra_scalars[20] = (unseen_fours as f32 / 4.0).min(2.0);
    extra_scalars[21] = unseen_rocket;
    extra_scalars[22] = unseen[12] as f32 / 4.0;
    extra_scalars[23] = (unseen[13] + unseen[14]) as f32 / 2.0;
}

/// 零分配原位写入完整 HyperDou v5 单桌特征（直接写入预分配的连续大数组切片）
pub fn encode_game_state_v5_into(
    game: &DouDizhuGame,
    planes_out: &mut [f32],
    scalars_out: &mut [f32],
    hist_out: &mut [f32],
    oracle_out: &mut [f32],
    belief_out: &mut [f32],
) {
    debug_assert_eq!(planes_out.len(), OBS_V5_PLANES_DIM);
    debug_assert_eq!(scalars_out.len(), OBS_V5_SCALAR_DIM);
    debug_assert_eq!(hist_out.len(), OBS_HIST_DIM);
    debug_assert_eq!(oracle_out.len(), OBS_ORACLE_DIM);
    debug_assert_eq!(belief_out.len(), OBS_BELIEF_DIM);

    let seat = game.acting_seat();
    let next_seat = (seat + 1) % 3;
    let prev_seat = (seat + 2) % 3;

    let my_hand = &game.seat_hands[seat];
    let next_hand = &game.seat_hands[next_seat];
    let prev_hand = &game.seat_hands[prev_seat];

    let mut unseen = EMPTY_CARDS;
    add_in_place(&mut unseen, next_hand);
    add_in_place(&mut unseen, prev_hand);

    let show_bottom = game.phase != Phase::Bidding && !game.is_draw;
    let rival = if game.phase == Phase::Playing {
        game.rival_move()
    } else {
        EMPTY_CARDS
    };

    // 1. 前 32x15 = 480 floats（与 v4 完全对齐）
    planes_out[0..60].copy_from_slice(&counts_to_plane60(my_hand));
    planes_out[60..120].copy_from_slice(&counts_to_plane60(&unseen));
    if show_bottom {
        planes_out[120..180].copy_from_slice(&counts_to_plane60(&game.three_landlord_cards_init));
        planes_out[180..240].copy_from_slice(&counts_to_plane60(&game.three_landlord_cards_rem));
    } else {
        planes_out[120..240].fill(0.0);
    }
    planes_out[240..300].copy_from_slice(&counts_to_plane60(&rival));
    planes_out[300..360]
        .copy_from_slice(&counts_to_plane60(&game.played_by_role[Role::Landlord as usize]));
    planes_out[360..420]
        .copy_from_slice(&counts_to_plane60(&game.played_by_role[Role::LandlordDown as usize]));
    planes_out[420..480]
        .copy_from_slice(&counts_to_plane60(&game.played_by_role[Role::LandlordUp as usize]));

    // 2. 前 84 floats 标量（与 v4 完全对齐）
    scalars_out[0..OBS_SCALAR_DIM].fill(0.0);
    match game.phase {
        Phase::Bidding => scalars_out[0] = 1.0,
        Phase::Doubling => scalars_out[1] = 1.0,
        Phase::Playing => scalars_out[2] = 1.0,
        Phase::Over => {}
    }
    if show_bottom {
        let role = game.seat_to_role[seat];
        scalars_out[3 + role as usize] = 1.0;
    }
    scalars_out[6 + seat] = 1.0;
    let my_cnt = total_cards(my_hand) as usize;
    let next_cnt = total_cards(next_hand) as usize;
    let prev_cnt = total_cards(prev_hand) as usize;
    scalars_out[9] = my_cnt as f32 / 20.0;
    scalars_out[10] = next_cnt as f32 / 20.0;
    scalars_out[11] = prev_cnt as f32 / 20.0;
    scalars_out[12] = game.bid_info[0] as f32 / 3.0;
    scalars_out[13] = game.bid_info[1] as f32 / 3.0;
    scalars_out[14] = game.bid_info[2] as f32 / 3.0;
    scalars_out[15] = game.highest_bid as f32 / 3.0;
    scalars_out[16] = game.role_double_mult[0] as f32 / 4.0;
    scalars_out[17] = game.role_double_mult[1] as f32 / 4.0;
    scalars_out[18] = game.role_double_mult[2] as f32 / 4.0;
    scalars_out[19] = (game.bomb_num as f32 / 6.0).min(2.0);
    scalars_out[20] = if game.spring { 1.0 } else { 0.0 };
    scalars_out[21] = if game.phase == Phase::Playing && rival == EMPTY_CARDS {
        1.0
    } else {
        0.0
    };
    if game.phase == Phase::Playing && rival != EMPTY_CARDS {
        let my_role = game.current_role;
        let is_teammate = my_role != Role::Landlord && game.last_valid_role != Role::Landlord;
        scalars_out[22] = if is_teammate { 1.0 } else { 0.0 };
    }
    scalars_out[23] = (game.step_count as f32 / 60.0).min(2.0);
    if (1..=20).contains(&my_cnt) {
        scalars_out[24 + my_cnt - 1] = 1.0;
    }
    if (1..=20).contains(&next_cnt) {
        scalars_out[44 + next_cnt - 1] = 1.0;
    }
    if (1..=20).contains(&prev_cnt) {
        scalars_out[64 + prev_cnt - 1] = 1.0;
    }

    // 3. v5 扩展 12x15 平面 + 24 维标量
    encode_v5_extra_into(
        game,
        &mut planes_out[OBS_PLANES_DIM..OBS_V5_PLANES_DIM],
        &mut scalars_out[OBS_SCALAR_DIM..OBS_V5_SCALAR_DIM],
    );

    // 4. 最近 30 步历史
    let hlen = game.play_history.len();
    let pad = HIST_LEN.saturating_sub(hlen);
    let pad_floats = pad * HIST_STEP_DIM;
    if pad_floats > 0 {
        hist_out[0..pad_floats].fill(0.0);
    }
    let start = hlen.saturating_sub(HIST_LEN);
    let mut off = pad_floats;
    for &(role, ref mv) in &game.play_history[start..] {
        hist_out[off..off + 60].copy_from_slice(&counts_to_plane60(mv));
        hist_out[off + 60] = 0.0;
        hist_out[off + 61] = 0.0;
        hist_out[off + 62] = 0.0;
        hist_out[off + 60 + role as usize] = 1.0;
        off += HIST_STEP_DIM;
    }

    // 5. 上帝视角明牌 (下家 60 + 上家 60)
    oracle_out[0..60].copy_from_slice(&counts_to_plane60(next_hand));
    oracle_out[60..120].copy_from_slice(&counts_to_plane60(prev_hand));

    // 6. 算牌标签 (下家 15 + 上家 15)
    for r in 0..NUM_RANKS {
        let denom = if r >= IDX_SMALL_JOKER { 1.0 } else { 4.0 };
        belief_out[r] = next_hand[r] as f32 / denom;
        belief_out[15 + r] = prev_hand[r] as f32 / denom;
    }
}

/// 将单个合法动作编码为 92 维 f32 特征（含牌型结构 + 出完该动作后的剩余手牌结构代价）
#[inline]
pub fn encode_action(action: &Action, hand: &CardCounts, out: &mut Vec<f32>) {
    match *action {
        Action::Bid(b) => {
            out.resize(out.len() + 60, 0.0);
            out.push(1.0); // is_bid
            out.push(0.0); // is_double
            out.push(if b == 0 { 1.0 } else { 0.0 }); // is_pass
            out.push(b as f32 / 3.0);
            out.resize(out.len() + 28, 0.0);
        }
        Action::Double(d) => {
            out.resize(out.len() + 60, 0.0);
            out.push(0.0);
            out.push(1.0);
            out.push(if d == 0 { 1.0 } else { 0.0 });
            out.push(d as f32 / 2.0);
            out.resize(out.len() + 28, 0.0);
        }
        Action::Play(ref mv) => {
            write_plane(mv, out);
            let n = total_cards(mv);
            out.push(0.0);
            out.push(0.0);
            out.push(if n == 0 { 1.0 } else { 0.0 });
            out.push(n as f32 / 20.0);
            let det = detect_move_type(mv);
            let mut type_oh = [0.0f32; 14];
            let tid = det.move_type as usize;
            if (1..=14).contains(&tid) {
                type_oh[tid - 1] = 1.0;
            }
            out.extend_from_slice(&type_oh);
            out.push(det.rank as f32 / 14.0);
            out.push(det.chain_len as f32 / 12.0);

            // 12 维出完该牌后的剩余手牌结构特征（让网络瞬间看懂“拆牌代价”和“一手清光”）
            let mut rem = *hand;
            let mut breaks_bomb = 0.0f32;
            let mut breaks_triple = 0.0f32;
            let mut breaks_pair = 0.0f32;
            for r in 0..NUM_RANKS {
                if mv[r] > 0 {
                    if hand[r] == 4 && mv[r] < 4 {
                        breaks_bomb = 1.0;
                    } else if hand[r] == 3 && mv[r] < 3 {
                        breaks_triple = 1.0;
                    } else if hand[r] == 2 && mv[r] < 2 {
                        breaks_pair = 1.0;
                    }
                    rem[r] = rem[r].saturating_sub(mv[r]);
                }
            }
            let rem_total = total_cards(&rem);
            let mut rem_singles = 0u8;
            let mut rem_pairs = 0u8;
            let mut rem_triples = 0u8;
            let mut rem_bombs = 0u8;
            for r in 0..IDX_SMALL_JOKER {
                match rem[r] {
                    1 => rem_singles += 1,
                    2 => rem_pairs += 1,
                    3 => rem_triples += 1,
                    4 => rem_bombs += 1,
                    _ => {}
                }
            }
            let rem_king_bomb = if rem[IDX_SMALL_JOKER] == 1 && rem[14] == 1 { 1.0f32 } else { 0.0 };
            let rem_twos = rem[12] as f32 / 4.0;
            let rem_jokers = (rem[IDX_SMALL_JOKER] + rem[14]) as f32 / 2.0;
            let is_win_move = if rem_total == 0 { 1.0f32 } else { 0.0 };
            // 粗估剩余手数（单+对+三+炸+单王）
            let est_turns = (rem_singles + rem_pairs + rem_triples + rem_bombs) as f32 / 12.0;

            out.push(is_win_move);
            out.push(rem_total as f32 / 20.0);
            out.push(rem_singles as f32 / 10.0);
            out.push(rem_pairs as f32 / 8.0);
            out.push(rem_triples as f32 / 5.0);
            out.push(rem_bombs as f32 / 4.0);
            out.push(rem_king_bomb);
            out.push(rem_twos);
            out.push(rem_jokers);
            out.push(breaks_bomb);
            out.push(breaks_triple);
            out.push(breaks_pair.max(est_turns * 0.5));
        }
    }
}
