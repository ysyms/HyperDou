//! 扑克牌编码与手牌计数表示
//!
//! 斗地主不区分花色，只看点数与张数，因此任意一手牌/出牌都可以无损表示为 `[u8; 15]`：
//! - 索引 0..=11 -> 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A（AlphaDou 编码 3..=14）
//! - 索引 12     -> 2（AlphaDou 编码 17）
//! - 索引 13     -> 小王 X（AlphaDou 编码 20）
//! - 索引 14     -> 大王 D（AlphaDou 编码 30）

pub const NUM_RANKS: usize = 15;
pub const IDX_TWO: usize = 12;
pub const IDX_SMALL_JOKER: usize = 13;
pub const IDX_BIG_JOKER: usize = 14;

/// 内部索引 (0..15) -> AlphaDou / DouZero 标准点数编码
pub const IDX_TO_ENV: [u8; NUM_RANKS] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30,
];

/// 内部索引 -> 人类可读符号
pub const IDX_TO_STR: [&str; NUM_RANKS] = [
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "X", "D",
];

/// AlphaDou 编码 -> 内部索引 (0..15)
#[inline]
pub fn env_to_idx(card: u8) -> Option<usize> {
    match card {
        3..=14 => Some((card - 3) as usize),
        17 => Some(IDX_TWO),
        20 => Some(IDX_SMALL_JOKER),
        30 => Some(IDX_BIG_JOKER),
        _ => None,
    }
}

/// 54 张完整牌堆（以内部索引表示）
pub fn full_deck() -> [u8; 54] {
    let mut deck = [0u8; 54];
    let mut p = 0;
    for rank in 0..=IDX_TWO {
        for _ in 0..4 {
            deck[p] = rank as u8;
            p += 1;
        }
    }
    deck[52] = IDX_SMALL_JOKER as u8;
    deck[53] = IDX_BIG_JOKER as u8;
    deck
}

/// 手牌/出牌计数数组，栈上固定 15 字节，零堆分配
pub type CardCounts = [u8; NUM_RANKS];

pub const EMPTY_CARDS: CardCounts = [0u8; NUM_RANKS];

#[inline]
pub fn total_cards(counts: &CardCounts) -> u8 {
    let mut sum = 0u8;
    for &c in counts.iter() {
        sum += c;
    }
    sum
}

/// 将 AlphaDou 点数列表 (如 [3, 3, 17, 20]) 转为 `[u8; 15]`
pub fn env_vec_to_counts(cards: &[u8]) -> Result<CardCounts, String> {
    let mut counts = EMPTY_CARDS;
    for &c in cards {
        let idx = env_to_idx(c).ok_or_else(|| format!("Invalid env card code: {}", c))?;
        counts[idx] += 1;
        let max_allowed = if idx >= IDX_SMALL_JOKER { 1 } else { 4 };
        if counts[idx] > max_allowed {
            return Err(format!("Too many cards of code {}", c));
        }
    }
    Ok(counts)
}

/// 将 `[u8; 15]` 转为升序排列的 AlphaDou 点数列表
pub fn counts_to_env_vec(counts: &CardCounts) -> Vec<u8> {
    let mut out = Vec::with_capacity(total_cards(counts) as usize);
    for (idx, &cnt) in counts.iter().enumerate() {
        let code = IDX_TO_ENV[idx];
        for _ in 0..cnt {
            out.push(code);
        }
    }
    out
}

/// 将 `[u8; 15]` 转为 4x15 的 0/1 矩阵（展平为 60 个 f32，供神经网络直接使用）
pub fn counts_to_plane60(counts: &CardCounts) -> [f32; 60] {
    let mut plane = [0.0f32; 60];
    for (col, &cnt) in counts.iter().enumerate() {
        for row in 0..(cnt as usize).min(4) {
            plane[row * NUM_RANKS + col] = 1.0;
        }
    }
    plane
}

/// 人类可读字符串（如 "334562XD" 或 "PASS"）
pub fn counts_to_pretty(counts: &CardCounts) -> String {
    let mut s = String::new();
    for (idx, &cnt) in counts.iter().enumerate() {
        for _ in 0..cnt {
            s.push_str(IDX_TO_STR[idx]);
        }
    }
    if s.is_empty() {
        "PASS".to_string()
    } else {
        s
    }
}

/// 检查 hand 是否包含 move_cards，若是则原地扣除
#[inline]
pub fn can_subtract(hand: &CardCounts, mv: &CardCounts) -> bool {
    for i in 0..NUM_RANKS {
        if hand[i] < mv[i] {
            return false;
        }
    }
    true
}

#[inline]
pub fn subtract_in_place(hand: &mut CardCounts, mv: &CardCounts) {
    for i in 0..NUM_RANKS {
        hand[i] -= mv[i];
    }
}

#[inline]
pub fn add_in_place(hand: &mut CardCounts, other: &CardCounts) {
    for i in 0..NUM_RANKS {
        hand[i] += other[i];
    }
}
