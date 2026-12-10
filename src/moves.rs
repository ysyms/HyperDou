//! 牌型识别与合法动作生成器（100% 对齐 AlphaDou / DouZero 规则）

use crate::cards::{
    total_cards, CardCounts, EMPTY_CARDS, IDX_BIG_JOKER, IDX_SMALL_JOKER, IDX_TWO, NUM_RANKS,
};

pub const MIN_STRAIGHT: usize = 5;
pub const MIN_PAIR_STRAIGHT: usize = 3;
pub const MIN_AIRPLANE: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MoveType {
    Pass = 0,
    Single = 1,
    Pair = 2,
    Triple = 3,
    Bomb = 4,
    KingBomb = 5,
    Triple1 = 6,
    Triple2 = 7,
    Straight = 8,
    PairStraight = 9,
    Airplane = 10,
    Airplane1 = 11,
    Airplane2 = 12,
    Four2 = 13,
    Four22 = 14,
    Invalid = 15,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedMove {
    pub move_type: MoveType,
    /// 主牌起始点数索引 (0..14)
    pub rank: usize,
    /// 连续长度（顺子/连对/飞机的链长，其他牌型为 1）
    pub chain_len: usize,
}

impl DetectedMove {
    #[inline]
    pub const fn invalid() -> Self {
        Self {
            move_type: MoveType::Invalid,
            rank: 0,
            chain_len: 0,
        }
    }
}

/// 判断手牌计数是否为炸弹（普通四张或王炸）
#[inline]
pub fn is_bomb(mv: &CardCounts) -> bool {
    let n = total_cards(mv);
    if n == 2 && mv[IDX_SMALL_JOKER] == 1 && mv[IDX_BIG_JOKER] == 1 {
        return true;
    }
    if n == 4 {
        for &c in mv.iter() {
            if c == 4 {
                return true;
            }
        }
    }
    false
}

/// 检查一段内部索引是否严格连续且不包含 2/小王/大王 (即全部在 0..12 之间)
#[inline]
fn is_continuous(ranks: &[usize]) -> bool {
    if ranks.is_empty() {
        return false;
    }
    if *ranks.last().unwrap() >= IDX_TWO {
        return false;
    }
    for w in ranks.windows(2) {
        if w[1] != w[0] + 1 {
            return false;
        }
    }
    true
}

/// 精确识别牌型（严格对齐 AlphaDou move_detector.py）
pub fn detect_move_type(mv: &CardCounts) -> DetectedMove {
    let size = total_cards(mv) as usize;
    if size == 0 {
        return DetectedMove {
            move_type: MoveType::Pass,
            rank: 0,
            chain_len: 0,
        };
    }

    // 收集按点数升序的非零项
    let mut ranks = [0usize; 15];
    let mut counts = [0u8; 15];
    let mut distinct = 0usize;
    let mut n1 = 0usize;
    let mut n2 = 0usize;
    let mut n3 = 0usize;
    let mut n4 = 0usize;

    for (idx, &c) in mv.iter().enumerate() {
        if c > 0 {
            ranks[distinct] = idx;
            counts[distinct] = c;
            distinct += 1;
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => return DetectedMove::invalid(),
            }
        }
    }

    let rslice = &ranks[..distinct];

    if size == 1 {
        return DetectedMove {
            move_type: MoveType::Single,
            rank: ranks[0],
            chain_len: 1,
        };
    }

    if size == 2 {
        if distinct == 1 && counts[0] == 2 {
            return DetectedMove {
                move_type: MoveType::Pair,
                rank: ranks[0],
                chain_len: 1,
            };
        }
        if mv[IDX_SMALL_JOKER] == 1 && mv[IDX_BIG_JOKER] == 1 {
            return DetectedMove {
                move_type: MoveType::KingBomb,
                rank: IDX_SMALL_JOKER,
                chain_len: 1,
            };
        }
        return DetectedMove::invalid();
    }

    if size == 3 {
        if distinct == 1 && counts[0] == 3 {
            return DetectedMove {
                move_type: MoveType::Triple,
                rank: ranks[0],
                chain_len: 1,
            };
        }
        return DetectedMove::invalid();
    }

    if size == 4 {
        if distinct == 1 && counts[0] == 4 {
            return DetectedMove {
                move_type: MoveType::Bomb,
                rank: ranks[0],
                chain_len: 1,
            };
        }
        if distinct == 2 && n3 == 1 && n1 == 1 {
            let triple_rank = if counts[0] == 3 { ranks[0] } else { ranks[1] };
            return DetectedMove {
                move_type: MoveType::Triple1,
                rank: triple_rank,
                chain_len: 1,
            };
        }
        return DetectedMove::invalid();
    }

    // 顺子 (size >= 5, 全为单张且连续)
    if n1 == size && is_continuous(rslice) {
        return DetectedMove {
            move_type: MoveType::Straight,
            rank: ranks[0],
            chain_len: size,
        };
    }

    // 三带二
    if size == 5 {
        if distinct == 2 && n3 == 1 && n2 == 1 {
            let triple_rank = if counts[0] == 3 { ranks[0] } else { ranks[1] };
            return DetectedMove {
                move_type: MoveType::Triple2,
                rank: triple_rank,
                chain_len: 1,
            };
        }
        return DetectedMove::invalid();
    }

    // 四带二单 (可以带一对同点或两单)
    if size == 6 && n4 == 1 && (n2 == 1 || n1 == 2) {
        let mut four_rank = 0;
        for i in 0..distinct {
            if counts[i] == 4 {
                four_rank = ranks[i];
                break;
            }
        }
        return DetectedMove {
            move_type: MoveType::Four2,
            rank: four_rank,
            chain_len: 1,
        };
    }

    // 四带两对 (兼容两个四张被识别为四带两对的情况，对齐 AlphaDou move_detector.py)
    if size == 8 && ((n4 == 1 && n2 == 2) || n4 == 2) {
        let mut four_rank = 0;
        for i in 0..distinct {
            if counts[i] == 4 {
                four_rank = ranks[i]; // 取最大的 4 张
            }
        }
        return DetectedMove {
            move_type: MoveType::Four22,
            rank: four_rank,
            chain_len: 1,
        };
    }

    // 连对 (size >= 6, 全为对子且连续)
    if distinct == n2 && distinct >= MIN_PAIR_STRAIGHT && is_continuous(rslice) {
        return DetectedMove {
            move_type: MoveType::PairStraight,
            rank: ranks[0],
            chain_len: distinct,
        };
    }

    // 飞机不带 (全为三张且连续)
    if distinct == n3 && distinct >= MIN_AIRPLANE && is_continuous(rslice) {
        return DetectedMove {
            move_type: MoveType::Airplane,
            rank: ranks[0],
            chain_len: distinct,
        };
    }

    // 飞机带单 / 飞机带对
    if n3 >= MIN_AIRPLANE && n4 == 0 {
        let mut triples = [0usize; 12];
        let mut tlen = 0usize;
        for i in 0..distinct {
            if counts[i] == 3 {
                triples[tlen] = ranks[i];
                tlen += 1;
            }
        }
        let tslice = &triples[..tlen];
        if is_continuous(tslice) {
            if tlen == n1 + n2 * 2 {
                return DetectedMove {
                    move_type: MoveType::Airplane1,
                    rank: triples[0],
                    chain_len: tlen,
                };
            }
            if tlen == n2 && n1 == 0 {
                return DetectedMove {
                    move_type: MoveType::Airplane2,
                    rank: triples[0],
                    chain_len: tlen,
                };
            }
        }
        // 特殊情形：4 个三张，其中 3 个连续组成飞机，另 1 个三张拆成 3 张单翼（总 12 张）
        if tlen == 4 && n1 == 0 && n2 == 0 {
            if is_continuous(&triples[1..4]) {
                return DetectedMove {
                    move_type: MoveType::Airplane1,
                    rank: triples[1],
                    chain_len: 3,
                };
            }
            if is_continuous(&triples[0..3]) {
                return DetectedMove {
                    move_type: MoveType::Airplane1,
                    rank: triples[0],
                    chain_len: 3,
                };
            }
        }
    }

    DetectedMove::invalid()
}

/// 在 `hand` 中，从除 `excluded` 外的剩余牌里，选择恰好 `k` 张单牌的所有去重组合（多重集组合）
fn gen_multiset_k(
    hand: &CardCounts,
    excluded_start: usize,
    excluded_end_excl: usize,
    k: usize,
    start_rank: usize,
    current: &mut CardCounts,
    out: &mut Vec<CardCounts>,
) {
    if k == 0 {
        out.push(*current);
        return;
    }
    if start_rank >= NUM_RANKS {
        return;
    }
    // 跳过被主牌占用的点数
    let mut r = start_rank;
    while r < NUM_RANKS {
        if r >= excluded_start && r < excluded_end_excl {
            r += 1;
            continue;
        }
        let avail = hand[r] as usize;
        if avail > 0 {
            let max_take = avail.min(k);
            // 先递归取 1..=max_take 张当前点数
            for take in 1..=max_take {
                current[r] += take as u8;
                gen_multiset_k(
                    hand,
                    excluded_start,
                    excluded_end_excl,
                    k - take,
                    r + 1,
                    current,
                    out,
                );
                current[r] -= take as u8;
            }
        }
        r += 1;
    }
}

/// 在 `hand` 中，从除 `excluded` 外的有至少 2 张的点数里，选择恰好 `k` 个**不同点数**的对子组合
fn gen_distinct_pairs_k(
    hand: &CardCounts,
    excluded_start: usize,
    excluded_end_excl: usize,
    k: usize,
    start_rank: usize,
    current: &mut CardCounts,
    out: &mut Vec<CardCounts>,
) {
    if k == 0 {
        out.push(*current);
        return;
    }
    let mut r = start_rank;
    while r < NUM_RANKS {
        if !(r >= excluded_start && r < excluded_end_excl) && hand[r] >= 2 {
            current[r] += 2;
            gen_distinct_pairs_k(
                hand,
                excluded_start,
                excluded_end_excl,
                k - 1,
                r + 1,
                current,
                out,
            );
            current[r] -= 2;
        }
        r += 1;
    }
}

fn push_singles(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..NUM_RANKS {
        if hand[r] >= 1 {
            let mut m = EMPTY_CARDS;
            m[r] = 1;
            out.push(m);
        }
    }
}

fn push_pairs(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] >= 2 {
            let mut m = EMPTY_CARDS;
            m[r] = 2;
            out.push(m);
        }
    }
}

fn push_triples(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] >= 3 {
            let mut m = EMPTY_CARDS;
            m[r] = 3;
            out.push(m);
        }
    }
}

fn push_bombs(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] == 4 {
            let mut m = EMPTY_CARDS;
            m[r] = 4;
            out.push(m);
        }
    }
}

fn push_king_bomb(hand: &CardCounts, out: &mut Vec<CardCounts>) {
    if hand[IDX_SMALL_JOKER] >= 1 && hand[IDX_BIG_JOKER] >= 1 {
        let mut m = EMPTY_CARDS;
        m[IDX_SMALL_JOKER] = 1;
        m[IDX_BIG_JOKER] = 1;
        out.push(m);
    }
}

fn push_triple1(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] >= 3 {
            for k in 0..NUM_RANKS {
                if k != r && hand[k] >= 1 {
                    let mut m = EMPTY_CARDS;
                    m[r] = 3;
                    m[k] = 1;
                    out.push(m);
                }
            }
        }
    }
}

fn push_triple2(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] >= 3 {
            for k in 0..IDX_SMALL_JOKER {
                if k != r && hand[k] >= 2 {
                    let mut m = EMPTY_CARDS;
                    m[r] = 3;
                    m[k] = 2;
                    out.push(m);
                }
            }
        }
    }
}

fn push_chains(
    hand: &CardCounts,
    repeat: u8,
    min_len: usize,
    fixed_len: Option<usize>,
    min_rank_excl: Option<usize>,
    out: &mut Vec<CardCounts>,
) {
    // 只有 0..12 (3..A) 可以连牌
    let start_min = min_rank_excl.map_or(0, |r| r + 1);
    let mut r = 0usize;
    while r < IDX_TWO {
        if hand[r] < repeat {
            r += 1;
            continue;
        }
        let seg_start = r;
        while r < IDX_TWO && hand[r] >= repeat {
            r += 1;
        }
        let seg_end = r;
        let seg_len = seg_end - seg_start;
        if seg_len < min_len {
            continue;
        }
        let (len_lo, len_hi) = match fixed_len {
            Some(fl) => {
                if fl > seg_len {
                    continue;
                }
                (fl, fl)
            }
            None => (min_len, seg_len),
        };
        for len in len_lo..=len_hi {
            let s_lo = seg_start.max(start_min);
            if s_lo + len > seg_end {
                continue;
            }
            for s in s_lo..=(seg_end - len) {
                let mut m = EMPTY_CARDS;
                for i in s..(s + len) {
                    m[i] = repeat;
                }
                out.push(m);
            }
        }
    }
}

fn push_airplane1(
    hand: &CardCounts,
    fixed_len: Option<usize>,
    min_rank_excl: Option<usize>,
    out: &mut Vec<CardCounts>,
) {
    let start_min = min_rank_excl.map_or(0, |r| r + 1);
    let mut r = 0usize;
    while r < IDX_TWO {
        if hand[r] < 3 {
            r += 1;
            continue;
        }
        let seg_start = r;
        while r < IDX_TWO && hand[r] >= 3 {
            r += 1;
        }
        let seg_end = r;
        let seg_len = seg_end - seg_start;
        if seg_len < MIN_AIRPLANE {
            continue;
        }
        let (len_lo, len_hi) = match fixed_len {
            Some(fl) => {
                if fl > seg_len {
                    continue;
                }
                (fl, fl)
            }
            None => (MIN_AIRPLANE, seg_len),
        };
        for len in len_lo..=len_hi {
            let s_lo = seg_start.max(start_min);
            if s_lo + len > seg_end {
                continue;
            }
            for s in s_lo..=(seg_end - len) {
                let mut base = EMPTY_CARDS;
                for i in s..(s + len) {
                    base[i] = 3;
                }
                gen_multiset_k(hand, s, s + len, len, 0, &mut base, out);
            }
        }
    }
}

fn push_airplane2(
    hand: &CardCounts,
    fixed_len: Option<usize>,
    min_rank_excl: Option<usize>,
    out: &mut Vec<CardCounts>,
) {
    let start_min = min_rank_excl.map_or(0, |r| r + 1);
    let mut r = 0usize;
    while r < IDX_TWO {
        if hand[r] < 3 {
            r += 1;
            continue;
        }
        let seg_start = r;
        while r < IDX_TWO && hand[r] >= 3 {
            r += 1;
        }
        let seg_end = r;
        let seg_len = seg_end - seg_start;
        if seg_len < MIN_AIRPLANE {
            continue;
        }
        let (len_lo, len_hi) = match fixed_len {
            Some(fl) => {
                if fl > seg_len {
                    continue;
                }
                (fl, fl)
            }
            None => (MIN_AIRPLANE, seg_len),
        };
        for len in len_lo..=len_hi {
            let s_lo = seg_start.max(start_min);
            if s_lo + len > seg_end {
                continue;
            }
            for s in s_lo..=(seg_end - len) {
                let mut base = EMPTY_CARDS;
                for i in s..(s + len) {
                    base[i] = 3;
                }
                gen_distinct_pairs_k(hand, s, s + len, len, 0, &mut base, out);
            }
        }
    }
}

fn push_four2(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] == 4 {
            let mut base = EMPTY_CARDS;
            base[r] = 4;
            gen_multiset_k(hand, r, r + 1, 2, 0, &mut base, out);
        }
    }
}

fn push_four22(hand: &CardCounts, min_rank_excl: Option<usize>, out: &mut Vec<CardCounts>) {
    let start = min_rank_excl.map_or(0, |r| r + 1);
    for r in start..IDX_SMALL_JOKER {
        if hand[r] == 4 {
            let mut base = EMPTY_CARDS;
            base[r] = 4;
            gen_distinct_pairs_k(hand, r, r + 1, 2, 0, &mut base, out);
        }
    }
}

/// 生成当前手牌在面对 `rival`（全 0 表示自由首出）时的所有合法出牌
pub fn generate_legal_moves(hand: &CardCounts, rival: &CardCounts) -> Vec<CardCounts> {
    let rival_det = detect_move_type(rival);
    let mut moves = Vec::with_capacity(64);

    match rival_det.move_type {
        MoveType::Pass => {
            // 自由出牌：不允许 PASS，生成全部 14 种合法牌型
            push_singles(hand, None, &mut moves);
            push_pairs(hand, None, &mut moves);
            push_triples(hand, None, &mut moves);
            push_bombs(hand, None, &mut moves);
            push_king_bomb(hand, &mut moves);
            push_triple1(hand, None, &mut moves);
            push_triple2(hand, None, &mut moves);
            push_chains(hand, 1, MIN_STRAIGHT, None, None, &mut moves);
            push_chains(hand, 2, MIN_PAIR_STRAIGHT, None, None, &mut moves);
            push_chains(hand, 3, MIN_AIRPLANE, None, None, &mut moves);
            push_airplane1(hand, None, None, &mut moves);
            push_airplane2(hand, None, None, &mut moves);
            push_four2(hand, None, &mut moves);
            push_four22(hand, None, &mut moves);
            return moves;
        }
        MoveType::Single => push_singles(hand, Some(rival_det.rank), &mut moves),
        MoveType::Pair => push_pairs(hand, Some(rival_det.rank), &mut moves),
        MoveType::Triple => push_triples(hand, Some(rival_det.rank), &mut moves),
        MoveType::Bomb => {
            push_bombs(hand, Some(rival_det.rank), &mut moves);
            push_king_bomb(hand, &mut moves);
            moves.push(EMPTY_CARDS);
            return moves;
        }
        MoveType::KingBomb => {
            moves.push(EMPTY_CARDS);
            return moves;
        }
        MoveType::Triple1 => push_triple1(hand, Some(rival_det.rank), &mut moves),
        MoveType::Triple2 => push_triple2(hand, Some(rival_det.rank), &mut moves),
        MoveType::Straight => push_chains(
            hand,
            1,
            MIN_STRAIGHT,
            Some(rival_det.chain_len),
            Some(rival_det.rank),
            &mut moves,
        ),
        MoveType::PairStraight => push_chains(
            hand,
            2,
            MIN_PAIR_STRAIGHT,
            Some(rival_det.chain_len),
            Some(rival_det.rank),
            &mut moves,
        ),
        MoveType::Airplane => push_chains(
            hand,
            3,
            MIN_AIRPLANE,
            Some(rival_det.chain_len),
            Some(rival_det.rank),
            &mut moves,
        ),
        MoveType::Airplane1 => {
            push_airplane1(hand, Some(rival_det.chain_len), Some(rival_det.rank), &mut moves);
        }
        MoveType::Airplane2 => {
            push_airplane2(hand, Some(rival_det.chain_len), Some(rival_det.rank), &mut moves);
        }
        MoveType::Four2 => push_four2(hand, Some(rival_det.rank), &mut moves),
        MoveType::Four22 => push_four22(hand, Some(rival_det.rank), &mut moves),
        MoveType::Invalid => {
            moves.push(EMPTY_CARDS);
            return moves;
        }
    }

    // 非炸弹/非王炸/非首出：都可以用炸弹、王炸或 PASS 响应
    push_bombs(hand, None, &mut moves);
    push_king_bomb(hand, &mut moves);
    moves.push(EMPTY_CARDS);
    moves
}
