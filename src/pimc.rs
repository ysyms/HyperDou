//! 100% 纯自博弈信念引导神经 PIMC 推演批量环境 (PimcWorldBatch)
//!
//! 严格遵守信息集完整性（零作弊、零外部模型）：
//! - 仅基于当前玩家的合法观察（己方手牌 + 公开已出牌记牌器 + 公开未出地主底牌 + 自家神经网络 Belief Head 预测），
//!   采样 W 个满足精确张数与公开底牌硬锚定约束的暗牌世界；
//! - 将 Top-K 个候选动作 × W 个暗牌世界展开为 K*W 个并行推演局面，利用 Rayon 多核并行编码与步进，
//!   由 Python 端单次 GPU 批量调用自家 DMC v4 网络完成 1~2 整圈 (2-ply / 5-ply) 神经前瞻推演！

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::cards::{add_in_place, subtract_in_place, total_cards, CardCounts, EMPTY_CARDS, NUM_RANKS};
use crate::endgame::sample_determinization;
use crate::game::{Action, DouDizhuGame, Phase, Role};
use crate::obs::{
    encode_action, encode_game_state, ACT_FEAT_DIM, OBS_BELIEF_DIM, OBS_HIST_DIM, OBS_ORACLE_DIM,
    OBS_PLANES_DIM, OBS_SCALAR_DIM,
};

#[inline]
fn f32_slice_to_pybytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyBytes> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * std::mem::size_of::<f32>())
    };
    PyBytes::new(py, bytes)
}

#[inline]
fn i32_slice_to_pybytes<'py>(py: Python<'py>, data: &[i32]) -> Bound<'py, PyBytes> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * std::mem::size_of::<i32>())
    };
    PyBytes::new(py, bytes)
}

struct EncodedItem {
    idx: usize,
    side_sign: i8,
    planes: Vec<f32>,
    scalars: Vec<f32>,
    hist: Vec<f32>,
    act_feats: Vec<f32>,
    act_count: i32,
    legal_acts: Vec<Action>,
}

/// 批量暗牌推演容器：维护 K*W 个独立克隆的 DouDizhuGame，支持高速批量观测编码与推进
#[pyclass]
pub struct PimcWorldBatch {
    games: Vec<DouDizhuGame>,
    cached_legal: Vec<Vec<Action>>,
    last_active: Vec<usize>,
    my_is_ll: bool,
    num_cands: usize,
    num_worlds: usize,
}

impl PimcWorldBatch {
    pub fn build_from_game(
        base_game: &DouDizhuGame,
        cand_indices: &[usize],
        belief30: &[f32],
        num_worlds: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if base_game.phase != Phase::Playing {
            return Err("PimcWorldBatch only supports Playing phase".to_string());
        }
        let legal = base_game.legal_actions();
        if cand_indices.is_empty() {
            return Err("cand_indices cannot be empty".to_string());
        }
        let mut cand_moves: Vec<CardCounts> = Vec::with_capacity(cand_indices.len());
        for &ci in cand_indices {
            if ci >= legal.len() {
                return Err(format!("cand index {} out of range ({})", ci, legal.len()));
            }
            match legal[ci] {
                Action::Play(mv) => cand_moves.push(mv),
                _ => return Err("Non-play action in Playing phase".to_string()),
            }
        }

        let my_role = base_game.current_role;
        let my_is_ll = my_role == Role::Landlord;
        let next_role = my_role.next();
        let prev_role = next_role.next();
        let next_seat = base_game.role_to_seat[next_role as usize];
        let prev_seat = base_game.role_to_seat[prev_role as usize];

        let next_total_need = total_cards(&base_game.seat_hands[next_seat]) as usize;

        // 严格公开信息：外面剩余暗牌总池 + 地主未出明底牌硬锚定
        let mut unseen = EMPTY_CARDS;
        add_in_place(&mut unseen, &base_game.seat_hands[next_seat]);
        add_in_place(&mut unseen, &base_game.seat_hands[prev_seat]);

        let mut pinned_next = EMPTY_CARDS;
        let mut pinned_prev = EMPTY_CARDS;
        if !my_is_ll {
            let mut known_ll = EMPTY_CARDS;
            for r in 0..NUM_RANKS {
                known_ll[r] = base_game.three_landlord_cards_rem[r].min(unseen[r]);
            }
            if next_role == Role::Landlord {
                pinned_next = known_ll;
            } else if prev_role == Role::Landlord {
                pinned_prev = known_ll;
            }
            subtract_in_place(&mut unseen, &known_ll);
        }
        let next_free_need = next_total_need.saturating_sub(total_cards(&pinned_next) as usize);

        let mut b_next = [0.5f32; 15];
        let mut b_prev = [0.5f32; 15];
        if belief30.len() >= 30 {
            b_next.copy_from_slice(&belief30[0..15]);
            b_prev.copy_from_slice(&belief30[15..30]);
        }

        // 先采样 W 个暗牌世界（所有候选动作共享同一批 W 个世界，实现配对降方差！）
        let mut worlds: Vec<(CardCounts, CardCounts)> = Vec::with_capacity(num_worlds);
        for w in 0..num_worlds {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((w as u64 + 1) * 0x9E3779B97F4A7C15),
            );
            worlds.push(sample_determinization(
                &unseen,
                next_free_need,
                &pinned_next,
                &pinned_prev,
                &b_next,
                &b_prev,
                &mut rng,
            ));
        }

        let total = cand_moves.len() * num_worlds;
        let mut games = Vec::with_capacity(total);
        for &mv in &cand_moves {
            for &(nh, ph) in &worlds {
                let mut g = base_game.clone();
                g.seat_hands[next_seat] = nh;
                g.seat_hands[prev_seat] = ph;
                g.step_play(mv)?;
                games.push(g);
            }
        }

        Ok(Self {
            cached_legal: vec![Vec::new(); total],
            last_active: Vec::new(),
            games,
            my_is_ll,
            num_cands: cand_moves.len(),
            num_worlds,
        })
    }
}

#[pymethods]
impl PimcWorldBatch {
    #[getter]
    pub fn num_cands(&self) -> usize {
        self.num_cands
    }

    #[getter]
    pub fn num_worlds(&self) -> usize {
        self.num_worlds
    }

    /// 批量编码所有尚未结束的推演局面，返回零拷贝字节数组供 GPU 一次前向评估
    pub fn get_active_obs<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Vec<usize>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<i8>,
    ) {
        let my_is_ll = self.my_is_ll;
        let items: Vec<EncodedItem> = py.allow_threads(|| {
            let active_ids: Vec<usize> = self
                .games
                .iter()
                .enumerate()
                .filter_map(|(i, g)| if g.phase != Phase::Over { Some(i) } else { None })
                .collect();

            active_ids
                .into_par_iter()
                .map(|idx| {
                    let g = &self.games[idx];
                    let mut planes = Vec::with_capacity(OBS_PLANES_DIM);
                    let mut scalars = Vec::with_capacity(OBS_SCALAR_DIM);
                    let mut hist = Vec::with_capacity(OBS_HIST_DIM);
                    let mut oracle = Vec::with_capacity(OBS_ORACLE_DIM);
                    let mut belief = Vec::with_capacity(OBS_BELIEF_DIM);
                    encode_game_state(g, &mut planes, &mut scalars, &mut hist, &mut oracle, &mut belief);

                    let acts = g.legal_actions();
                    let hand = &g.seat_hands[g.acting_seat()];
                    let mut act_feats = Vec::with_capacity(acts.len() * ACT_FEAT_DIM);
                    for a in &acts {
                        encode_action(a, hand, &mut act_feats);
                    }
                    let side_sign = if (g.current_role == Role::Landlord) == my_is_ll {
                        1i8
                    } else {
                        -1i8
                    };
                    EncodedItem {
                        idx,
                        side_sign,
                        planes,
                        scalars,
                        hist,
                        act_feats,
                        act_count: acts.len() as i32,
                        legal_acts: acts,
                    }
                })
                .collect()
        });

        let n = items.len();
        let mut active_indices = Vec::with_capacity(n);
        let mut side_signs = Vec::with_capacity(n);
        let mut planes_all = Vec::with_capacity(n * OBS_PLANES_DIM);
        let mut scalars_all = Vec::with_capacity(n * OBS_SCALAR_DIM);
        let mut hist_all = Vec::with_capacity(n * OBS_HIST_DIM);
        let total_af: usize = items.iter().map(|x| x.act_feats.len()).sum();
        let mut af_all = Vec::with_capacity(total_af);
        let mut ac_all = Vec::with_capacity(n);

        self.last_active.clear();
        for item in items {
            active_indices.push(item.idx);
            self.last_active.push(item.idx);
            side_signs.push(item.side_sign);
            planes_all.extend_from_slice(&item.planes);
            scalars_all.extend_from_slice(&item.scalars);
            hist_all.extend_from_slice(&item.hist);
            af_all.extend_from_slice(&item.act_feats);
            ac_all.push(item.act_count);
            self.cached_legal[item.idx] = item.legal_acts;
        }

        (
            active_indices,
            f32_slice_to_pybytes(py, &planes_all),
            f32_slice_to_pybytes(py, &scalars_all),
            f32_slice_to_pybytes(py, &hist_all),
            f32_slice_to_pybytes(py, &af_all),
            i32_slice_to_pybytes(py, &ac_all),
            side_signs,
        )
    }

    /// 对上一轮 get_active_obs 返回的活跃局面批量执行一步动作
    pub fn step_active(&mut self, py: Python<'_>, action_indices: Vec<usize>) -> PyResult<()> {
        if action_indices.len() != self.last_active.len() {
            return Err(PyValueError::new_err(format!(
                "action_indices len {} != last_active len {}",
                action_indices.len(),
                self.last_active.len()
            )));
        }
        let pairs: Vec<(usize, usize)> = self
            .last_active
            .iter()
            .copied()
            .zip(action_indices.into_iter())
            .collect();

        let res: Result<(), String> = py.allow_threads(|| {
            for (idx, a_i) in pairs {
                let act = self.cached_legal[idx]
                    .get(a_i)
                    .copied()
                    .ok_or_else(|| format!("action idx {} out of bounds for slot {}", a_i, idx))?;
                match act {
                    Action::Play(mv) => self.games[idx].step_play(mv)?,
                    _ => return Err("Unexpected non-play action in PIMC step".to_string()),
                }
            }
            Ok(())
        });
        res.map_err(PyValueError::new_err)
    }

    /// 返回全部 K*W 个局面的终局标记与己方视角精确胜负值 (+1.0 / -1.0 / 0.0)
    pub fn get_terminal_status(&self) -> (Vec<u8>, Vec<f32>) {
        let mut is_over = Vec::with_capacity(self.games.len());
        let mut vals = Vec::with_capacity(self.games.len());
        for g in &self.games {
            if g.phase == Phase::Over {
                is_over.push(1);
                if g.is_draw {
                    vals.push(0.0);
                } else {
                    let ll_won = g.landlord_won.unwrap_or(false);
                    vals.push(if ll_won == self.my_is_ll { 1.0 } else { -1.0 });
                }
            } else {
                is_over.push(0);
                vals.push(0.0);
            }
        }
        (is_over, vals)
    }
}
