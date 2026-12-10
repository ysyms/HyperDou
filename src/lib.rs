//! PyO3 Python 绑定：将高速 Rust 斗地主引擎暴露给 Python

pub mod cards;
pub mod endgame;
pub mod endgame_v6;
pub mod fsm134;
pub mod game;
pub mod moves;
pub mod obs;
pub mod pimc;
pub mod vec_env;
pub mod vec_ftt_v6;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::cards::{counts_to_env_vec, counts_to_plane60, counts_to_pretty, env_vec_to_counts};
use crate::game::{Action, DouDizhuGame, GameConfig, Phase, Role, ScoreMode};
use crate::moves::{detect_move_type as rs_detect_move_type, generate_legal_moves as rs_gen_legal};
use crate::obs::{
    encode_action, encode_game_state, encode_game_state_v5_into, ACT_FEAT_DIM, OBS_BELIEF_DIM,
    OBS_HIST_DIM, OBS_ORACLE_DIM, OBS_PLANES_DIM, OBS_SCALAR_DIM, OBS_V5_PLANES_DIM,
    OBS_V5_SCALAR_DIM,
};
use crate::vec_env::VecGamePool;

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

#[inline]
fn i64_slice_to_pybytes<'py>(py: Python<'py>, data: &[i64]) -> Bound<'py, PyBytes> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * std::mem::size_of::<i64>())
    };
    PyBytes::new(py, bytes)
}

fn parse_score_mode(mode: &str) -> PyResult<ScoreMode> {
    match mode {
        "alphadou" => Ok(ScoreMode::AlphaDou),
        "exponential" => Ok(ScoreMode::Exponential),
        _ => Err(PyValueError::new_err(format!(
            "Unknown score_mode '{}', expected 'alphadou' or 'exponential'",
            mode
        ))),
    }
}

/// 单桌斗地主环境（支持叫分 0/1/2/3、可选加倍、出牌、结算与完整状态查询）
#[pyclass]
pub struct DouDizhuEnv {
    game: DouDizhuGame,
    rng: SmallRng,
}

#[pymethods]
impl DouDizhuEnv {
    #[new]
    #[pyo3(signature = (enable_double=false, allow_super_double=false, score_mode="alphadou", seed=42))]
    pub fn new(
        enable_double: bool,
        allow_super_double: bool,
        score_mode: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = GameConfig {
            enable_double,
            allow_super_double,
            score_mode: parse_score_mode(score_mode)?,
        };
        Ok(Self {
            game: DouDizhuGame::new(cfg),
            rng: SmallRng::seed_from_u64(seed),
        })
    }

    /// 随机洗牌发牌并重置对局
    pub fn reset(&mut self) {
        self.game.reset_random(&mut self.rng);
    }

    /// 固定地主随机洗牌发牌并重置（直接进入出牌阶段，对齐三方出牌镜像基线）
    pub fn reset_fixed_landlord(&mut self) {
        self.game.reset_fixed_landlord(&mut self.rng);
    }

    /// 用指定发牌初始化（AlphaDou 点数编码：3..14, 17, 20, 30）
    pub fn reset_with_cards(
        &mut self,
        first: Vec<u16>,
        second: Vec<u16>,
        third: Vec<u16>,
        bottom: Vec<u16>,
    ) -> PyResult<()> {
        let to_u8 = |v: Vec<u16>| -> Vec<u8> { v.into_iter().map(|x| x as u8).collect() };
        self.game
            .reset_with_env_cards(&to_u8(first), &to_u8(second), &to_u8(third), &to_u8(bottom))
            .map_err(PyValueError::new_err)
    }

    /// 当前阶段字符串："bidding" | "doubling" | "playing" | "over"
    #[getter]
    pub fn phase(&self) -> &'static str {
        match self.game.phase {
            Phase::Bidding => "bidding",
            Phase::Doubling => "doubling",
            Phase::Playing => "playing",
            Phase::Over => "over",
        }
    }

    #[getter]
    pub fn is_over(&self) -> bool {
        self.game.phase == Phase::Over
    }

    #[getter]
    pub fn is_draw(&self) -> bool {
        self.game.is_draw
    }

    /// 当前需要决策的原始座位号 (0, 1, 2)
    #[getter]
    pub fn acting_seat(&self) -> usize {
        self.game.acting_seat()
    }

    /// 当前需要决策的角色名（叫分阶段返回 "first"/"second"/"third"，之后返回 "landlord"/"landlord_down"/"landlord_up"）
    #[getter]
    pub fn acting_position(&self) -> &'static str {
        match self.game.phase {
            Phase::Bidding => match self.game.bid_turn {
                0 => "first",
                1 => "second",
                _ => "third",
            },
            Phase::Doubling => self.game.doubling_role().as_str(),
            Phase::Playing => self.game.current_role.as_str(),
            Phase::Over => "over",
        }
    }

    #[getter]
    pub fn bid_info(&self) -> [i8; 3] {
        self.game.bid_info
    }

    #[getter]
    pub fn highest_bid(&self) -> u8 {
        self.game.highest_bid
    }

    #[getter]
    pub fn bomb_num(&self) -> u32 {
        self.game.bomb_num
    }

    #[getter]
    pub fn spring(&self) -> bool {
        self.game.spring
    }

    /// 按 [landlord, landlord_down, landlord_up] 顺序返回加倍倍数
    #[getter]
    pub fn role_double_mult(&self) -> [i32; 3] {
        self.game.role_double_mult
    }

    /// 按原始座位 [first, second, third] 返回最终得分
    #[getter]
    pub fn seat_scores(&self) -> [f32; 3] {
        self.game.seat_scores
    }

    /// 按角色 [landlord, landlord_down, landlord_up] 返回最终得分
    #[getter]
    pub fn role_scores(&self) -> [f32; 3] {
        self.game.role_scores
    }

    /// 返回胜方："landlord" | "farmer" | "draw" | None
    #[getter]
    pub fn winner(&self) -> Option<&'static str> {
        if self.game.phase != Phase::Over {
            return None;
        }
        if self.game.is_draw {
            return Some("draw");
        }
        match self.game.landlord_won {
            Some(true) => Some("landlord"),
            Some(false) => Some("farmer"),
            None => None,
        }
    }

    /// 返回初始 3 张底牌（AlphaDou 编码）
    #[getter]
    pub fn three_landlord_cards(&self) -> Vec<u16> {
        counts_to_env_vec(&self.game.three_landlord_cards_init)
            .into_iter()
            .map(|x| x as u16)
            .collect()
    }

    /// 按原始座位 [0, 1, 2] 返回各自角色名（叫分阶段均为 ""）
    #[getter]
    pub fn seat_roles(&self) -> [&'static str; 3] {
        if self.game.phase == Phase::Bidding || self.game.is_draw {
            ["", "", ""]
        } else {
            [
                self.game.seat_to_role[0].as_str(),
                self.game.seat_to_role[1].as_str(),
                self.game.seat_to_role[2].as_str(),
            ]
        }
    }

    /// 按原始座位 [0, 1, 2] 返回各自个人加倍倍率
    #[getter]
    pub fn seat_double_mult(&self) -> [i32; 3] {
        if self.game.phase == Phase::Bidding || self.game.is_draw {
            [1, 1, 1]
        } else {
            [
                self.game.role_double_mult[self.game.seat_to_role[0] as usize],
                self.game.role_double_mult[self.game.seat_to_role[1] as usize],
                self.game.role_double_mult[self.game.seat_to_role[2] as usize],
            ]
        }
    }

    /// 获取当前所有合法动作（统一返回 List[List[int]]，叫分如 [[0],[1],[2],[3]]，加倍如 [[0],[1]]，出牌如 [[3,3],[20,30],[]]）
    pub fn legal_actions(&self) -> Vec<Vec<u16>> {
        self.game
            .legal_actions()
            .into_iter()
            .map(|a| match a {
                Action::Bid(b) => vec![b as u16],
                Action::Double(d) => vec![d as u16],
                Action::Play(mv) => counts_to_env_vec(&mv).into_iter().map(|x| x as u16).collect(),
            })
            .collect()
    }

    /// 执行一步动作（接收 List[int]：叫分传 [0..3]，加倍传 [0..2]，出牌传牌点数列表或 [] 表示不出）
    pub fn step(&mut self, action: Vec<u16>) -> PyResult<()> {
        match self.game.phase {
            Phase::Bidding => {
                if action.len() != 1 {
                    return Err(PyValueError::new_err("Bid action must have length 1"));
                }
                self.game
                    .step_bid(action[0] as u8)
                    .map_err(PyValueError::new_err)
            }
            Phase::Doubling => {
                if action.len() != 1 {
                    return Err(PyValueError::new_err("Double action must have length 1"));
                }
                self.game
                    .step_double(action[0] as u8)
                    .map_err(PyValueError::new_err)
            }
            Phase::Playing => {
                let raw: Vec<u8> = action.into_iter().map(|x| x as u8).collect();
                let mv = env_vec_to_counts(&raw).map_err(PyValueError::new_err)?;
                self.game.step_play(mv).map_err(PyValueError::new_err)
            }
            Phase::Over => Err(PyValueError::new_err("Game is already over")),
        }
    }

    /// 获取当前三家手牌（按原始座位 0, 1, 2）
    pub fn seat_hands(&self) -> [Vec<u16>; 3] {
        [
            counts_to_env_vec(&self.game.seat_hands[0])
                .into_iter()
                .map(|x| x as u16)
                .collect(),
            counts_to_env_vec(&self.game.seat_hands[1])
                .into_iter()
                .map(|x| x as u16)
                .collect(),
            counts_to_env_vec(&self.game.seat_hands[2])
                .into_iter()
                .map(|x| x as u16)
                .collect(),
        ]
    }

    /// 获取当前某角色的 4x15 展平 60 维特征（供后续神经网络直接消费）
    pub fn current_hand_plane60(&self) -> Vec<f32> {
        let seat = self.game.acting_seat();
        counts_to_plane60(&self.game.seat_hands[seat]).to_vec()
    }

    /// 获取指定角色剩余手牌（仅叫分完成后有意义）
    pub fn role_hand(&self, role: &str) -> PyResult<Vec<u16>> {
        let r = match role {
            "landlord" => Role::Landlord,
            "landlord_down" => Role::LandlordDown,
            "landlord_up" => Role::LandlordUp,
            _ => return Err(PyValueError::new_err("Invalid role name")),
        };
        Ok(self
            .game
            .role_hand_env(r)
            .into_iter()
            .map(|x| x as u16)
            .collect())
    }

    pub fn last_valid_move(&self) -> Vec<u16> {
        counts_to_env_vec(&self.game.rival_move())
            .into_iter()
            .map(|x| x as u16)
            .collect()
    }

    pub fn format_cards(&self, cards: Vec<u16>) -> PyResult<String> {
        let raw: Vec<u8> = cards.into_iter().map(|x| x as u8).collect();
        let c = env_vec_to_counts(&raw).map_err(PyValueError::new_err)?;
        Ok(counts_to_pretty(&c))
    }

    /// 导出当前单桌状态与全部合法动作特征（与 VecDouDizhuEnv 完全一致，供单桌推理与评测使用）
    pub fn encode_obs<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<Vec<u16>>,
    ) {
        let mut planes = Vec::with_capacity(OBS_PLANES_DIM);
        let mut scalars = Vec::with_capacity(OBS_SCALAR_DIM);
        let mut hist = Vec::with_capacity(OBS_HIST_DIM);
        let mut oracle = Vec::with_capacity(OBS_ORACLE_DIM);
        let mut belief = Vec::with_capacity(OBS_BELIEF_DIM);
        encode_game_state(
            &self.game,
            &mut planes,
            &mut scalars,
            &mut hist,
            &mut oracle,
            &mut belief,
        );
        let acts = self.game.legal_actions();
        let hand = &self.game.seat_hands[self.game.acting_seat()];
        let mut act_feats = Vec::with_capacity(acts.len() * ACT_FEAT_DIM);
        let mut act_lists = Vec::with_capacity(acts.len());
        for a in &acts {
            encode_action(a, hand, &mut act_feats);
            let lst = match a {
                Action::Bid(b) => vec![*b as u16],
                Action::Double(d) => vec![*d as u16],
                Action::Play(mv) => counts_to_env_vec(mv).into_iter().map(|x| x as u16).collect(),
            };
            act_lists.push(lst);
        }
        (
            f32_slice_to_pybytes(py, &planes),
            f32_slice_to_pybytes(py, &scalars),
            f32_slice_to_pybytes(py, &hist),
            f32_slice_to_pybytes(py, &act_feats),
            act_lists,
        )
    }

    /// 导出 HyperDou v5 单桌完整扩展特征（44x15 牌面含过牌 Void 掩码 + 108 维标量含原生手牌拆解）
    pub fn encode_obs_v5<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<Vec<u16>>,
    ) {
        let mut planes = vec![0.0f32; OBS_V5_PLANES_DIM];
        let mut scalars = vec![0.0f32; OBS_V5_SCALAR_DIM];
        let mut hist = vec![0.0f32; OBS_HIST_DIM];
        let mut oracle = vec![0.0f32; OBS_ORACLE_DIM];
        let mut belief = vec![0.0f32; OBS_BELIEF_DIM];
        encode_game_state_v5_into(
            &self.game,
            &mut planes,
            &mut scalars,
            &mut hist,
            &mut oracle,
            &mut belief,
        );
        let acts = self.game.legal_actions();
        let hand = &self.game.seat_hands[self.game.acting_seat()];
        let mut act_feats = Vec::with_capacity(acts.len() * ACT_FEAT_DIM);
        let mut act_lists = Vec::with_capacity(acts.len());
        for a in &acts {
            encode_action(a, hand, &mut act_feats);
            let lst = match a {
                Action::Bid(b) => vec![*b as u16],
                Action::Double(d) => vec![*d as u16],
                Action::Play(mv) => counts_to_env_vec(mv).into_iter().map(|x| x as u16).collect(),
            };
            act_lists.push(lst);
        }
        (
            f32_slice_to_pybytes(py, &planes),
            f32_slice_to_pybytes(py, &scalars),
            f32_slice_to_pybytes(py, &hist),
            f32_slice_to_pybytes(py, &act_feats),
            act_lists,
        )
    }

    /// 方案 C 残局搜索：根据算牌头输出的 30 维概率，并行采样 W 个暗牌世界并做 Alpha-Beta 搜索
    /// 返回与 `legal_actions()` 一一对应的搜索胜率分数列表 [-1.0, +1.0]
    #[pyo3(signature = (belief30, num_worlds=16, max_depth=14, node_budget=2500, seed=42))]
    pub fn search_endgame(
        &self,
        py: Python<'_>,
        belief30: Vec<f32>,
        num_worlds: usize,
        max_depth: u8,
        node_budget: usize,
        seed: u64,
    ) -> Vec<f32> {
        let acts = self.game.legal_actions();
        let moves: Vec<cards::CardCounts> = acts
            .into_iter()
            .filter_map(|a| match a {
                Action::Play(mv) => Some(mv),
                _ => None,
            })
            .collect();
        py.allow_threads(|| {
            endgame::search_endgame_moves(
                &self.game,
                &moves,
                &belief30,
                num_worlds,
                max_depth,
                node_budget,
                seed,
            )
        })
    }

    /// 创建 100% 纯自博弈信念引导神经 PIMC 批量推演环境（仅用公开信息 + 自家 Belief，零作弊）
    #[pyo3(signature = (cand_indices, belief30, num_worlds=16, seed=42))]
    pub fn create_pimc_batch(
        &self,
        cand_indices: Vec<usize>,
        belief30: Vec<f32>,
        num_worlds: usize,
        seed: u64,
    ) -> PyResult<pimc::PimcWorldBatch> {
        pimc::PimcWorldBatch::build_from_game(
            &self.game,
            &cand_indices,
            &belief30,
            num_worlds,
            seed,
        )
        .map_err(PyValueError::new_err)
    }
}

/// Rayon 多核并行向量化环境（用于高吞吐自博弈与压测）
#[pyclass]
pub struct VecDouDizhuEnv {
    pool: VecGamePool,
}

#[pymethods]
impl VecDouDizhuEnv {
    #[new]
    #[pyo3(signature = (num_envs=512, enable_double=false, allow_super_double=false, score_mode="alphadou", seed=42, fixed_landlord_ratio=0.0))]
    pub fn new(
        num_envs: usize,
        enable_double: bool,
        allow_super_double: bool,
        score_mode: &str,
        seed: u64,
        fixed_landlord_ratio: f32,
    ) -> PyResult<Self> {
        let cfg = GameConfig {
            enable_double,
            allow_super_double,
            score_mode: parse_score_mode(score_mode)?,
        };
        Ok(Self {
            pool: VecGamePool::new_with_regime(num_envs, cfg, seed, fixed_landlord_ratio),
        })
    }

    /// 释放 Python GIL，在 Rust Rayon 线程池上全速并行推进所有桌
    pub fn rollout_random_parallel(
        &mut self,
        py: Python<'_>,
        steps_per_env: usize,
    ) -> (u64, u64, u64) {
        py.allow_threads(|| self.pool.rollout_random_parallel(steps_per_env))
    }

    /// 批量导出全部 N 桌观测特征（零拷贝 bytes -> numpy.frombuffer）
    pub fn get_batch_obs<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let batch = py.allow_threads(|| self.pool.get_batch_obs());
        (
            f32_slice_to_pybytes(py, &batch.planes),
            f32_slice_to_pybytes(py, &batch.scalars),
            f32_slice_to_pybytes(py, &batch.history),
            f32_slice_to_pybytes(py, &batch.oracle),
            f32_slice_to_pybytes(py, &batch.belief),
            f32_slice_to_pybytes(py, &batch.act_feats),
            i32_slice_to_pybytes(py, &batch.act_counts),
            i32_slice_to_pybytes(py, &batch.acting_seats),
            i32_slice_to_pybytes(py, &batch.phases),
        )
    }

    /// HyperDou v5 批量零分配导出全部 N 桌扩展观测特征 + 可选闲置 CPU 精确残局双明牌标签
    #[pyo3(signature = (solve_endgame_cards=0, solve_node_budget=0))]
    pub fn get_batch_obs_v5<'py>(
        &mut self,
        py: Python<'py>,
        solve_endgame_cards: u8,
        solve_node_budget: usize,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        py.allow_threads(|| {
            self.pool
                .fill_batch_obs_v5(solve_endgame_cards, solve_node_budget)
        });
        (
            f32_slice_to_pybytes(py, &self.pool.v5_planes),
            f32_slice_to_pybytes(py, &self.pool.v5_scalars),
            f32_slice_to_pybytes(py, &self.pool.v5_history),
            f32_slice_to_pybytes(py, &self.pool.v5_oracle),
            f32_slice_to_pybytes(py, &self.pool.v5_belief),
            f32_slice_to_pybytes(py, &self.pool.v5_act_feats),
            i32_slice_to_pybytes(py, &self.pool.v5_act_counts),
            i32_slice_to_pybytes(py, &self.pool.v5_acting_seats),
            i32_slice_to_pybytes(py, &self.pool.v5_phases),
            f32_slice_to_pybytes(py, &self.pool.v5_exact_v),
        )
    }

    /// 批量执行动作下标（Rayon 多核并行推进并自动重置已完局的桌）
    pub fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        action_indices: Vec<usize>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<i8>,
        Bound<'py, PyBytes>,
    )> {
        let res = py
            .allow_threads(|| self.pool.step_batch(&action_indices))
            .map_err(PyValueError::new_err)?;
        Ok((
            PyBytes::new(py, &res.dones),
            f32_slice_to_pybytes(py, &res.seat_scores),
            res.winners,
            PyBytes::new(py, &res.is_draws),
        ))
    }
}

/// 工具函数：识别单手牌类型 (type_id, rank_env, chain_len)
#[pyfunction]
pub fn detect_move_type(cards: Vec<u16>) -> PyResult<(u8, u8, usize)> {
    let raw: Vec<u8> = cards.into_iter().map(|x| x as u8).collect();
    let counts = env_vec_to_counts(&raw).map_err(PyValueError::new_err)?;
    let det = rs_detect_move_type(&counts);
    let rank_env = if det.move_type as u8 == 0 || det.move_type as u8 == 15 {
        0
    } else {
        cards::IDX_TO_ENV[det.rank]
    };
    Ok((det.move_type as u8, rank_env, det.chain_len))
}

/// 工具函数：给定手牌与上家牌，直接生成所有合法出牌
#[pyfunction]
pub fn generate_legal_moves(hand: Vec<u16>, rival: Vec<u16>) -> PyResult<Vec<Vec<u16>>> {
    let h_raw: Vec<u8> = hand.into_iter().map(|x| x as u8).collect();
    let r_raw: Vec<u8> = rival.into_iter().map(|x| x as u8).collect();
    let h = env_vec_to_counts(&h_raw).map_err(PyValueError::new_err)?;
    let r = env_vec_to_counts(&r_raw).map_err(PyValueError::new_err)?;
    Ok(rs_gen_legal(&h, &r)
        .into_iter()
        .map(|m| counts_to_env_vec(&m).into_iter().map(|x| x as u16).collect())
        .collect())
}

/// HyperDou v6 零拷贝并发 134-FSM 向量环境 (支持 15x8 / 15x10 / 30 离散 token + 成对镜像 + 三模态)
#[pyclass]
pub struct VecFttEnvV6 {
    pool: vec_ftt_v6::VecFttPoolV6,
    buf_obs: Vec<u8>,
    buf_ora: Vec<u8>,
    buf_glob: Vec<u8>,
    buf_masks: Vec<u8>,
    buf_ep_ids: Vec<i64>,
    buf_roles: Vec<u8>,
    buf_seats: Vec<u8>,
}

#[pymethods]
impl VecFttEnvV6 {
    #[new]
    #[pyo3(signature = (num_envs=2048, p_pure=0.35, p_bid123=0.30, seed=2026))]
    pub fn new(num_envs: usize, p_pure: f32, p_bid123: f32, seed: u64) -> PyResult<Self> {
        if num_envs < 2 || num_envs % 2 != 0 {
            return Err(PyValueError::new_err("num_envs must be an even integer >= 2"));
        }
        let pool = vec_ftt_v6::VecFttPoolV6::new(
            num_envs,
            p_pure,
            p_bid123,
            fsm134::FsmRules::default(),
            seed,
        );
        Ok(Self {
            pool,
            buf_obs: vec![0u8; num_envs * cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_OBS_SLOTS],
            buf_ora: vec![0u8; num_envs * cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_ORA_SLOTS],
            buf_glob: vec![0u8; num_envs * vec_ftt_v6::FTT_GLOBAL_SLOTS],
            buf_masks: vec![0u8; num_envs * fsm134::NUM_FSM_ACTIONS],
            buf_ep_ids: vec![0i64; num_envs],
            buf_roles: vec![0u8; num_envs],
            buf_seats: vec![0u8; num_envs],
        })
    }

    /// 零堆分配返回本步 (obs_u8, ora_u8, glob_u8, masks_u8, ep_ids_i64, roles_u8, seats_u8)
    pub fn observe_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        py.allow_threads(|| {
            self.pool.observe_batch(
                &mut self.buf_obs,
                &mut self.buf_ora,
                &mut self.buf_glob,
                &mut self.buf_masks,
                &mut self.buf_ep_ids,
                &mut self.buf_roles,
                &mut self.buf_seats,
            );
        });
        (
            PyBytes::new(py, &self.buf_obs),
            PyBytes::new(py, &self.buf_ora),
            PyBytes::new(py, &self.buf_glob),
            PyBytes::new(py, &self.buf_masks),
            i64_slice_to_pybytes(py, &self.buf_ep_ids),
            PyBytes::new(py, &self.buf_roles),
            PyBytes::new(py, &self.buf_seats),
        )
    }

    /// 并行推进 134 维微步动作，返回 (dones_u8, is_draws_u8, seat_scores_f32, macro_committed_u8)
    pub fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions_134: Vec<usize>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        if actions_134.len() != self.pool.slots.len() {
            return Err(PyValueError::new_err("actions_134 length mismatch"));
        }
        let res = py.allow_threads(|| self.pool.step_batch(&actions_134));
        let n = res.len();
        let mut dones = Vec::with_capacity(n);
        let mut draws = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n * 3);
        let mut commits = Vec::with_capacity(n);
        for (d, dr, sc, cm) in res {
            dones.push(d as u8);
            draws.push(dr as u8);
            scores.extend_from_slice(&sc);
            commits.push(cm as u8);
        }
        Ok((
            PyBytes::new(py, &dones),
            PyBytes::new(py, &draws),
            f32_slice_to_pybytes(py, &scores),
            PyBytes::new(py, &commits),
        ))
    }
}

/// 工具函数：将外部单步老师的整牌出牌（AlphaDou 编码，空列表表示 PASS）无损编码为规范 134-FSM 微步序列
#[pyfunction]
pub fn encode_play_move_134(cards: Vec<u16>) -> PyResult<Vec<usize>> {
    let raw: Vec<u8> = cards.into_iter().map(|x| x as u8).collect();
    let counts = env_vec_to_counts(&raw).map_err(PyValueError::new_err)?;
    fsm134::encode_play_move(&counts).map_err(PyValueError::new_err)
}

/// 批量回放外部教师对局（FPDou / PerfectDou / AlphaDou / v5.5）并转为 134-FSM 紧凑训练张量字节流
/// 支持开启 Rust 64MB L3 无锁精确残局覆写 (endgame_overwrite_cards > 0)
#[pyfunction]
#[pyo3(signature = (first, second, third, bottom, bid_actions, double_actions, play_moves, mode=0, endgame_overwrite_cards=18, endgame_node_budget=40000))]
pub fn replay_teacher_game_v6<'py>(
    py: Python<'py>,
    first: Vec<u8>,
    second: Vec<u8>,
    third: Vec<u8>,
    bottom: Vec<u8>,
    bid_actions: Vec<u8>,
    double_actions: Vec<u8>,
    play_moves: Vec<Vec<u8>>,
    mode: u8,
    endgame_overwrite_cards: u8,
    endgame_node_budget: usize,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    usize,
    usize,
    usize,
)> {
    let rm = match mode {
        0 => vec_ftt_v6::RuleModeV6::PurePlay,
        1 => vec_ftt_v6::RuleModeV6::Bid123,
        _ => vec_ftt_v6::RuleModeV6::Bid123Double,
    };
    let rep = py.allow_threads(|| {
        let tt = if endgame_overwrite_cards > 0 {
            Some(endgame_v6::LockFreeTT::new_pow2(16))
        } else {
            None
        };
        vec_ftt_v6::replay_teacher_game_v6(
            &first,
            &second,
            &third,
            &bottom,
            &bid_actions,
            &double_actions,
            &play_moves,
            rm,
            endgame_overwrite_cards,
            endgame_node_budget,
            tt.as_ref(),
        )
    }).map_err(PyValueError::new_err)?;

    Ok((
        PyBytes::new(py, &rep.obs),
        PyBytes::new(py, &rep.ora),
        PyBytes::new(py, &rep.glob),
        PyBytes::new(py, &rep.masks),
        PyBytes::new(py, &rep.acts),
        PyBytes::new(py, &rep.roles),
        f32_slice_to_pybytes(py, &rep.targets),
        PyBytes::new(py, &rep.exact_flags),
        rep.num_micros,
        rep.num_macros,
        rep.exact_overwrites,
    ))
}

/// HyperDou v6 单局 134-FSM 推理与盲测适配器（与训练 VecFttEnvV6 编码 100% 字节一致）
#[pyclass]
pub struct FttSingleEnvV6 {
    slot: vec_ftt_v6::FttEnvSlot,
    next_ep_id: i64,
}

#[pymethods]
impl FttSingleEnvV6 {
    #[new]
    pub fn new() -> Self {
        let deck = cards::full_deck();
        let game = vec_ftt_v6::VecFttPoolV6::init_game_with_deck(&deck, vec_ftt_v6::RuleModeV6::PurePlay);
        Self {
            slot: vec_ftt_v6::FttEnvSlot {
                game,
                fsm: fsm134::Fsm134::new(fsm134::FsmRules::default()),
                mode: vec_ftt_v6::RuleModeV6::PurePlay,
                ep_id: 1,
                pair_id: 0,
                is_mirror_b: false,
            },
            next_ep_id: 2,
        }
    }

    /// 按指定四手牌 (AlphaDou 编码 3..14,17,20,30) 重置单局，mode="pure" | "bid123" | "full"
    #[pyo3(signature = (first, second, third, bottom, mode="pure"))]
    pub fn reset_with_cards(
        &mut self,
        first: Vec<u16>,
        second: Vec<u16>,
        third: Vec<u16>,
        bottom: Vec<u16>,
        mode: &str,
    ) -> PyResult<()> {
        if first.len() != 17 || second.len() != 17 || third.len() != 17 || bottom.len() != 3 {
            return Err(PyValueError::new_err("Expected 17, 17, 17, 3 cards"));
        }
        let mut deck = [0u8; 54];
        for (i, &c) in first.iter().enumerate() {
            deck[i] = vec_ftt_v6::env_card_to_rank(c as u8).map_err(PyValueError::new_err)? as u8;
        }
        for (i, &c) in second.iter().enumerate() {
            deck[17 + i] = vec_ftt_v6::env_card_to_rank(c as u8).map_err(PyValueError::new_err)? as u8;
        }
        for (i, &c) in third.iter().enumerate() {
            deck[34 + i] = vec_ftt_v6::env_card_to_rank(c as u8).map_err(PyValueError::new_err)? as u8;
        }
        for (i, &c) in bottom.iter().enumerate() {
            deck[51 + i] = vec_ftt_v6::env_card_to_rank(c as u8).map_err(PyValueError::new_err)? as u8;
        }
        let rm = match mode {
            "pure" => vec_ftt_v6::RuleModeV6::PurePlay,
            "bid123" => vec_ftt_v6::RuleModeV6::Bid123,
            "full" => vec_ftt_v6::RuleModeV6::Bid123Double,
            _ => return Err(PyValueError::new_err(format!("Unknown mode: {}", mode))),
        };
        self.slot.game = vec_ftt_v6::VecFttPoolV6::init_game_with_deck(&deck, rm);
        self.slot.fsm = fsm134::Fsm134::new(fsm134::FsmRules::default());
        self.slot.mode = rm;
        self.slot.ep_id = self.next_ep_id;
        self.next_ep_id += 1;
        Ok(())
    }

    /// 导出当前微步的 (obs[120], glob[30], mask[134], ep_id, role_code, seat)
    pub fn observe<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        i64,
        u8,
        u8,
    ) {
        let mut obs = [0u8; cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_OBS_SLOTS];
        let mut ora = [0u8; cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_ORA_SLOTS];
        let mut glob = [0u8; vec_ftt_v6::FTT_GLOBAL_SLOTS];
        vec_ftt_v6::encode_ftt_tokens_into(&self.slot.game, &self.slot.fsm, self.slot.mode, &mut obs, &mut ora, &mut glob);
        let mask_b = self.slot.legal_mask();
        let mut mask_u8 = [0u8; fsm134::NUM_FSM_ACTIONS];
        for i in 0..fsm134::NUM_FSM_ACTIONS {
            mask_u8[i] = mask_b[i] as u8;
        }
        let (seat, _, _, rcode) = vec_ftt_v6::acting_seats_and_role(&self.slot.game);
        (
            PyBytes::new(py, &obs),
            PyBytes::new(py, &glob),
            PyBytes::new(py, &mask_u8),
            self.slot.ep_id,
            rcode,
            seat as u8,
        )
    }

    /// 推进 1 个 134-FSM 微步，返回 (macro_committed, done, committed_macro_action_or_None)
    pub fn step_micro(&mut self, action_id: usize) -> PyResult<(bool, bool, Option<Vec<u16>>)> {
        match self.slot.game.phase {
            Phase::Bidding | Phase::Doubling => {
                let macro_act = self.slot.fsm.step_preplay(action_id).map_err(PyValueError::new_err)?;
                let (g_act, out_vec) = match macro_act {
                    fsm134::MacroAction::Bid(b) => (Action::Bid(b), vec![b as u16]),
                    fsm134::MacroAction::Double(d) => {
                        let dv = if d { 1u8 } else { 0u8 };
                        (Action::Double(dv), vec![dv as u16])
                    }
                    fsm134::MacroAction::Play(_) => {
                        return Err(PyValueError::new_err("Play action in preplay phase"));
                    }
                };
                self.slot.game.step(g_act).map_err(PyValueError::new_err)?;
                self.slot.fsm.reset();
                Ok((true, self.slot.game.phase == Phase::Over, Some(out_vec)))
            }
            Phase::Playing => {
                if let Some(mv) = self.slot.fsm.step_play(action_id).map_err(PyValueError::new_err)? {
                    self.slot.game.step(Action::Play(mv)).map_err(PyValueError::new_err)?;
                    let cards_vec: Vec<u16> = counts_to_env_vec(&mv).into_iter().map(|x| x as u16).collect();
                    Ok((true, self.slot.game.phase == Phase::Over, Some(cards_vec)))
                } else {
                    Ok((false, false, None))
                }
            }
            Phase::Over => Ok((false, true, None)),
        }
    }

    /// 将外部对手的一步宏动作 (叫分/加倍/出牌列表) 编码为规范 134-FSM 微步 ID 列表，供同步滚动 KV Cache
    pub fn encode_external_macro(&self, action: Vec<u16>) -> PyResult<Vec<usize>> {
        match self.slot.game.phase {
            Phase::Bidding => {
                if action.len() != 1 || action[0] > 3 {
                    return Err(PyValueError::new_err("Invalid bid action"));
                }
                Ok(vec![fsm134::ACT_BID_0 + (action[0] as usize)])
            }
            Phase::Doubling => {
                if action.len() != 1 {
                    return Err(PyValueError::new_err("Invalid double action"));
                }
                let id = if action[0] == 0 {
                    fsm134::ACT_DOUBLE_NO
                } else {
                    fsm134::ACT_DOUBLE_YES
                };
                Ok(vec![id])
            }
            Phase::Playing => {
                let raw: Vec<u8> = action.into_iter().map(|x| x as u8).collect();
                let counts = env_vec_to_counts(&raw).map_err(PyValueError::new_err)?;
                fsm134::encode_play_move(&counts).map_err(PyValueError::new_err)
            }
            Phase::Over => Ok(vec![]),
        }
    }

    #[getter]
    pub fn done(&self) -> bool {
        self.slot.game.phase == Phase::Over
    }

    #[getter]
    pub fn is_draw(&self) -> bool {
        self.slot.game.is_draw
    }

    #[getter]
    pub fn bomb_num(&self) -> u32 {
        self.slot.game.bomb_num
    }

    #[getter]
    pub fn seat_scores(&self) -> [f32; 3] {
        self.slot.game.seat_scores
    }

    #[getter]
    pub fn landlord_won(&self) -> Option<bool> {
        self.slot.game.landlord_won
    }

    /// 零开销深拷贝单局状态（用于精准 134-FSM 多微步链式宏动作概率展开，彻底杜绝带牌冲突）
    pub fn clone_env(&self) -> Self {
        Self {
            slot: self.slot.clone(),
            next_ep_id: self.next_ep_id,
        }
    }

    /// 执行完整宏动作后，在 M 个 Yomi-FTT 暗牌世界下用与训练 100% 字节一致的 Rust 编码器
    /// 批量生成下一行动者的 (obs[M*120], ora[M*150], glob[M*30], mask[M*134], done, hero_terminal_score, next_to_hero_scale)
    pub fn encode_after_macro_worlds<'py>(
        &self,
        py: Python<'py>,
        action: Vec<u16>,
        hands_a_flat: Vec<u8>, // M * 15 (原局面下家 A 的暗牌点数张数)
        hands_b_flat: Vec<u8>, // M * 15 (原局面上家 B 的暗牌点数张数)
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        bool,
        f32,
        f32,
    )> {
        let num_worlds = hands_a_flat.len() / cards::NUM_RANKS;
        if num_worlds == 0
            || hands_a_flat.len() != num_worlds * cards::NUM_RANKS
            || hands_b_flat.len() != num_worlds * cards::NUM_RANKS
        {
            return Err(PyValueError::new_err("Invalid hands_a_flat / hands_b_flat length"));
        }

        let (hero_seat, seat_a, seat_b, hero_role) = vec_ftt_v6::acting_seats_and_role(&self.slot.game);
        let micro_ids = self.encode_external_macro(action)?;
        let mut base_after = self.slot.clone();
        for mid in micro_ids {
            base_after.step_micro(mid).map_err(PyValueError::new_err)?;
        }

        // 零和换算系数：将下一行动者的分数视角精确换算回当前 Hero 视角
        let next_to_hero_scale: f32 = match hero_role {
            0 => -2.0, // Hero=地主(±2M), Next=下家农民(∓1M) -> S_hero = -2 * S_next
            1 => 1.0,  // Hero=下家农民, Next=上家农民队友 -> S_hero = +1 * S_next
            2 => -0.5, // Hero=上家农民(∓1M), Next=地主(±2M) -> S_hero = -0.5 * S_next
            _ => -1.0,
        };

        if base_after.game.phase == Phase::Over {
            let term_sc = base_after.game.seat_scores[hero_seat];
            return Ok((
                PyBytes::new(py, &[]),
                PyBytes::new(py, &[]),
                PyBytes::new(py, &[]),
                PyBytes::new(py, &[]),
                true,
                term_sc,
                next_to_hero_scale,
            ));
        }

        let obs_stride = cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_OBS_SLOTS;
        let ora_stride = cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_ORA_SLOTS;
        let glob_stride = vec_ftt_v6::FTT_GLOBAL_SLOTS;
        let mask_stride = fsm134::NUM_FSM_ACTIONS;

        let mut out_obs = vec![0u8; num_worlds * obs_stride];
        let mut out_ora = vec![0u8; num_worlds * ora_stride];
        let mut out_glob = vec![0u8; num_worlds * glob_stride];
        let mut out_mask = vec![0u8; num_worlds * mask_stride];

        for m in 0..num_worlds {
            let mut w_slot = base_after.clone();
            let off_h = m * cards::NUM_RANKS;
            let mut ha = cards::EMPTY_CARDS;
            let mut hb = cards::EMPTY_CARDS;
            ha.copy_from_slice(&hands_a_flat[off_h..off_h + cards::NUM_RANKS]);
            hb.copy_from_slice(&hands_b_flat[off_h..off_h + cards::NUM_RANKS]);
            w_slot.game.seat_hands[seat_a] = ha;
            w_slot.game.seat_hands[seat_b] = hb;

            vec_ftt_v6::encode_ftt_tokens_into(
                &w_slot.game,
                &w_slot.fsm,
                w_slot.mode,
                &mut out_obs[m * obs_stride..(m + 1) * obs_stride],
                &mut out_ora[m * ora_stride..(m + 1) * ora_stride],
                &mut out_glob[m * glob_stride..(m + 1) * glob_stride],
            );
            let mk = w_slot.legal_mask();
            let mk_sl = &mut out_mask[m * mask_stride..(m + 1) * mask_stride];
            for a in 0..mask_stride {
                mk_sl[a] = mk[a] as u8;
            }
        }

        Ok((
            PyBytes::new(py, &out_obs),
            PyBytes::new(py, &out_ora),
            PyBytes::new(py, &out_glob),
            PyBytes::new(py, &out_mask),
            false,
            0.0,
            next_to_hero_scale,
        ))
    }

    /// 80 MB L3 全局无锁置换表 + 精确多世界 Alpha-Beta（直吃 Yomi-FTT 联合粒子，零边缘化损失！）
    /// 返回 (scores[K] in [-1,+1] 或 NaN, solved_ratios[K] in [0,1])
    #[pyo3(signature = (cand_moves, hands_a_flat, hands_b_flat, node_budget=25000))]
    pub fn solve_endgame_v6_worlds(
        &self,
        py: Python<'_>,
        cand_moves: Vec<Vec<u16>>,
        hands_a_flat: Vec<u8>,
        hands_b_flat: Vec<u8>,
        node_budget: usize,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        use rayon::prelude::*;

        let num_worlds = hands_a_flat.len() / cards::NUM_RANKS;
        if num_worlds == 0
            || hands_a_flat.len() != num_worlds * cards::NUM_RANKS
            || hands_b_flat.len() != num_worlds * cards::NUM_RANKS
        {
            return Err(PyValueError::new_err("Invalid hands_a_flat / hands_b_flat length"));
        }

        let g = &self.slot.game;
        if g.phase != Phase::Playing || cand_moves.is_empty() {
            return Ok((vec![f32::NAN; cand_moves.len()], vec![0.0; cand_moves.len()]));
        }

        let my_role = g.current_role as usize;
        let next_role = (my_role + 1) % 3;
        let prev_role = (my_role + 2) % 3;
        let my_seat = g.role_to_seat[my_role];
        let my_hand = g.seat_hands[my_seat];
        let my_total = cards::total_cards(&my_hand);
        let hero_sign: f32 = if my_role == 0 { 1.0 } else { -1.0 };

        let mut parsed_moves: Vec<cards::CardCounts> = Vec::with_capacity(cand_moves.len());
        for mv in cand_moves {
            let raw: Vec<u8> = mv.into_iter().map(|x| x as u8).collect();
            parsed_moves.push(env_vec_to_counts(&raw).map_err(PyValueError::new_err)?);
        }

        let base_last = g.last_valid_move;
        let base_passes = g.consecutive_passes;
        let base_bombs = g.bomb_num.min(7) as u8;

        let out = py.allow_threads(|| {
            let tt = global_v6_tt();
            let k = parsed_moves.len();
            // 构造 M 个精确 FastStateV6 世界
            let mut worlds: Vec<endgame_v6::FastStateV6> = Vec::with_capacity(num_worlds);
            for m in 0..num_worlds {
                let off = m * cards::NUM_RANKS;
                let mut ha = cards::EMPTY_CARDS;
                let mut hb = cards::EMPTY_CARDS;
                ha.copy_from_slice(&hands_a_flat[off..off + cards::NUM_RANKS]);
                hb.copy_from_slice(&hands_b_flat[off..off + cards::NUM_RANKS]);
                let mut hands = [cards::EMPTY_CARDS; 3];
                hands[my_role] = my_hand;
                hands[next_role] = ha;
                hands[prev_role] = hb;
                worlds.push(endgame_v6::FastStateV6 {
                    hands,
                    turn: my_role,
                    last_move: base_last,
                    passes: base_passes,
                    bomb_num: base_bombs,
                });
            }

            // 并行求解 K × M 网格，共享 80 MB L3 LockFreeTT
            let flat_res: Vec<Option<f32>> = (0..(k * num_worlds))
                .into_par_iter()
                .map(|idx| {
                    let ci = idx / num_worlds;
                    let wi = idx % num_worlds;
                    let mv = &parsed_moves[ci];
                    if cards::total_cards(mv) == my_total {
                        return Some(1.0f32);
                    }
                    let nxt = worlds[wi].apply_move(mv);
                    let mut budget = node_budget;
                    endgame_v6::exact_ab_shared_tt(&nxt, 36, &mut budget, tt)
                        .map(|v| (v as f32) * hero_sign)
                })
                .collect();

            let mut scores = vec![f32::NAN; k];
            let mut ratios = vec![0.0f32; k];
            for ci in 0..k {
                let mut sum = 0.0f32;
                let mut solved = 0usize;
                for wi in 0..num_worlds {
                    if let Some(v) = flat_res[ci * num_worlds + wi] {
                        sum += v;
                        solved += 1;
                    }
                }
                let ratio = (solved as f32) / (num_worlds as f32);
                ratios[ci] = ratio;
                if ratio >= 0.70 {
                    scores[ci] = sum / (solved as f32);
                }
            }
            (scores, ratios)
        });
        Ok(out)
    }

    /// 炸弹倍率感知 + 公共信息集防策略融合残局求解器（16 线程 + 80 MB L3 TT）：
    /// 返回 `(ev_per_cand[K], world_q_flat[K * W], solved_ratios[K])`，
    /// 分值按根倍率 `1 << root_bomb_num.min(6)` 归一化 (+1.0=普通赢, +2.0=炸1炸赢, -2.0=挨1炸输)！
    #[pyo3(signature = (cand_moves, hands_a_flat, hands_b_flat, world_weights=None, node_budget=30000))]
    pub fn solve_endgame_v6_antifusion(
        &self,
        py: Python<'_>,
        cand_moves: Vec<Vec<u16>>,
        hands_a_flat: Vec<u8>,
        hands_b_flat: Vec<u8>,
        world_weights: Option<Vec<f32>>,
        node_budget: usize,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let g = &self.slot.game;
        if g.phase != Phase::Playing {
            return Err(PyValueError::new_err("solve_endgame_v6_antifusion only valid in Playing phase"));
        }
        let num_worlds = hands_a_flat.len() / cards::NUM_RANKS;
        if num_worlds == 0
            || hands_a_flat.len() != num_worlds * cards::NUM_RANKS
            || hands_b_flat.len() != num_worlds * cards::NUM_RANKS
        {
            return Err(PyValueError::new_err("hands_a_flat / hands_b_flat shape mismatch"));
        }
        let weights: Vec<f32> = match world_weights {
            Some(w) if w.len() == num_worlds => w,
            _ => vec![1.0 / (num_worlds as f32); num_worlds],
        };

        let my_role = g.current_role as usize;
        let next_role = (my_role + 1) % 3;
        let prev_role = (my_role + 2) % 3;
        let my_seat = g.role_to_seat[my_role];
        let my_hand = g.seat_hands[my_seat];

        let mut parsed_moves: Vec<cards::CardCounts> = Vec::with_capacity(cand_moves.len());
        for mv in cand_moves {
            let raw: Vec<u8> = mv.into_iter().map(|x| x as u8).collect();
            parsed_moves.push(env_vec_to_counts(&raw).map_err(PyValueError::new_err)?);
        }

        let base_last = g.last_valid_move;
        let base_passes = g.consecutive_passes;
        let base_bombs = g.bomb_num.min(6) as u8;

        let out = py.allow_threads(|| {
            let tt = global_v6_tt();
            let mut worlds: Vec<(endgame_v6::FastStateV6, f32)> = Vec::with_capacity(num_worlds);
            for m in 0..num_worlds {
                let off = m * cards::NUM_RANKS;
                let mut ha = cards::EMPTY_CARDS;
                let mut hb = cards::EMPTY_CARDS;
                ha.copy_from_slice(&hands_a_flat[off..off + cards::NUM_RANKS]);
                hb.copy_from_slice(&hands_b_flat[off..off + cards::NUM_RANKS]);
                let mut hands = [cards::EMPTY_CARDS; 3];
                hands[my_role] = my_hand;
                hands[next_role] = ha;
                hands[prev_role] = hb;
                worlds.push((
                    endgame_v6::FastStateV6 {
                        hands,
                        turn: my_role,
                        last_move: base_last,
                        passes: base_passes,
                        bomb_num: base_bombs,
                    },
                    weights[m],
                ));
            }
            endgame_v6::solve_antifusion_mult_cands(&worlds, &parsed_moves, my_role, node_budget, tt)
        });
        Ok(out)
    }

    /// PuB-MMD-DLS 核心 Rust 公开 DAG 推演原语：
    /// 从当前根局面出发，对 P 个二部耦合世界 (grid_hands_flat: P * 45 u8, 标准角色序 [0=L,1=D,2=U])
    /// 逐一精确重放公开宏动作序列 action_path，返回：
    /// (alive[P], done[P], term_scores[P], obs[P*120], ora[P*150], glob[P*30], mask[P*134],
    ///  hands_out[P*45], acting_role, total_cards_rem, bomb_num, passes, last_move_15, act_to_hero_scale)
    pub fn eval_pub_dag_node<'py>(
        &self,
        py: Python<'py>,
        grid_hands_flat: Vec<u8>,
        action_path: Vec<Vec<u16>>,
    ) -> PyResult<(
        (
            Vec<u8>,
            Vec<u8>,
            Vec<f32>,
            Bound<'py, PyBytes>,
            Bound<'py, PyBytes>,
            Bound<'py, PyBytes>,
            Bound<'py, PyBytes>,
            Bound<'py, PyBytes>,
        ),
        (u8, u8, u8, u8, Vec<u8>, f32),
    )> {
        let p_worlds = grid_hands_flat.len() / 45;
        if p_worlds == 0 || grid_hands_flat.len() != p_worlds * 45 {
            return Err(PyValueError::new_err("grid_hands_flat must be P * 45 bytes"));
        }
        let mut parsed_path: Vec<cards::CardCounts> = Vec::with_capacity(action_path.len());
        for mv in action_path {
            let raw: Vec<u8> = mv.into_iter().map(|x| x as u8).collect();
            parsed_path.push(env_vec_to_counts(&raw).map_err(PyValueError::new_err)?);
        }

        let (hero_seat, _, _, hero_role) = vec_ftt_v6::acting_seats_and_role(&self.slot.game);
        let role_to_seat = self.slot.game.role_to_seat;

        let obs_stride = cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_OBS_SLOTS;
        let ora_stride = cards::NUM_RANKS * vec_ftt_v6::FTT_LOCAL_ORA_SLOTS;
        let glob_stride = vec_ftt_v6::FTT_GLOBAL_SLOTS;
        let mask_stride = fsm134::NUM_FSM_ACTIONS;

        let mut alive = vec![0u8; p_worlds];
        let mut done = vec![0u8; p_worlds];
        let mut term_scores = vec![0.0f32; p_worlds];
        let mut out_obs = vec![0u8; p_worlds * obs_stride];
        let mut out_ora = vec![0u8; p_worlds * ora_stride];
        let mut out_glob = vec![0u8; p_worlds * glob_stride];
        let mut out_mask = vec![0u8; p_worlds * mask_stride];
        let mut out_hands = vec![0u8; p_worlds * 45];

        let mut meta_set = false;
        let mut acting_role_out: u8 = ((hero_role as usize + parsed_path.len()) % 3) as u8;
        let mut total_cards_out: u8 = 54;
        let mut bomb_num_out: u8 = self.slot.game.bomb_num.min(7) as u8;
        let mut passes_out: u8 = self.slot.game.consecutive_passes;
        let mut last_mv_out = self.slot.game.last_valid_move;

        for p in 0..p_worlds {
            let mut w_slot = self.slot.clone();
            let off = p * 45;
            for r in 0..3 {
                let mut hr = cards::EMPTY_CARDS;
                hr.copy_from_slice(&grid_hands_flat[off + r * 15..off + (r + 1) * 15]);
                w_slot.game.seat_hands[role_to_seat[r]] = hr;
            }
            w_slot.fsm.reset();

            let mut ok = true;
            for mv in &parsed_path {
                if w_slot.game.phase != Phase::Playing {
                    ok = false;
                    break;
                }
                if w_slot.game.step(Action::Play(*mv)).is_err() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            alive[p] = 1;
            if w_slot.game.phase == Phase::Over {
                done[p] = 1;
                term_scores[p] = w_slot.game.seat_scores[hero_seat];
                if !meta_set {
                    bomb_num_out = w_slot.game.bomb_num.min(7) as u8;
                }
                continue;
            }

            if !meta_set {
                meta_set = true;
                acting_role_out = w_slot.game.current_role as u8;
                total_cards_out = cards::total_cards(&w_slot.game.seat_hands[0])
                    + cards::total_cards(&w_slot.game.seat_hands[1])
                    + cards::total_cards(&w_slot.game.seat_hands[2]);
                bomb_num_out = w_slot.game.bomb_num.min(7) as u8;
                passes_out = w_slot.game.consecutive_passes;
                last_mv_out = w_slot.game.last_valid_move;
            }

            for r in 0..3 {
                let hr = &w_slot.game.seat_hands[role_to_seat[r]];
                out_hands[off + r * 15..off + (r + 1) * 15].copy_from_slice(hr);
            }

            vec_ftt_v6::encode_ftt_tokens_into(
                &w_slot.game,
                &w_slot.fsm,
                w_slot.mode,
                &mut out_obs[p * obs_stride..(p + 1) * obs_stride],
                &mut out_ora[p * ora_stride..(p + 1) * ora_stride],
                &mut out_glob[p * glob_stride..(p + 1) * glob_stride],
            );
            let mk = w_slot.legal_mask();
            let mk_sl = &mut out_mask[p * mask_stride..(p + 1) * mask_stride];
            for a in 0..mask_stride {
                mk_sl[a] = mk[a] as u8;
            }
        }

        // 将当前节点 acting_role_out 的分数视角精确换算回根节点 hero_role 视角
        let act_to_hero_scale: f32 = match (hero_role, acting_role_out) {
            (0, 0) => 1.0,
            (0, 1) | (0, 2) => -2.0,
            (1, 0) | (2, 0) => -0.5,
            (1, 1) | (1, 2) | (2, 1) | (2, 2) => 1.0,
            _ => 1.0,
        };

        Ok((
            (
                alive,
                done,
                term_scores,
                PyBytes::new(py, &out_obs),
                PyBytes::new(py, &out_ora),
                PyBytes::new(py, &out_glob),
                PyBytes::new(py, &out_mask),
                PyBytes::new(py, &out_hands),
            ),
            (
                acting_role_out,
                total_cards_out,
                bomb_num_out,
                passes_out,
                last_mv_out.to_vec(),
                act_to_hero_scale,
            ),
        ))
    }
}

fn global_v6_tt() -> &'static endgame_v6::LockFreeTT {
    use std::sync::OnceLock;
    static GLOBAL_TT: OnceLock<endgame_v6::LockFreeTT> = OnceLock::new();
    GLOBAL_TT.get_or_init(|| endgame_v6::LockFreeTT::new_slots(endgame_v6::HOT_TT_SLOTS_80MB))
}

/// 批量求解任意一组 <=24 牌残局状态（共享 80 MB L3 无锁置换表，16 线程并行）
/// hands_flat: N * 45 u8 (标准角色序 0=地主, 1=下家, 2=上家)
/// 返回 Vec<f32> (长度 N): +1.0 Hero必胜, -1.0 Hero必败, NaN 超时未搜穿
#[pyfunction]
#[pyo3(signature = (hands_flat, turns, last_moves_flat, passes, bombs, hero_role, node_budget=25000, multiplier_aware=false))]
fn solve_endgame_v6_batch_states(
    py: Python<'_>,
    hands_flat: Vec<u8>,
    turns: Vec<u8>,
    last_moves_flat: Vec<u8>,
    passes: Vec<u8>,
    bombs: Vec<u8>,
    hero_role: u8,
    node_budget: usize,
    multiplier_aware: bool,
) -> PyResult<Vec<f32>> {
    use rayon::prelude::*;
    let n = turns.len();
    if hands_flat.len() != n * 45 || last_moves_flat.len() != n * 15 || passes.len() != n || bombs.len() != n {
        return Err(PyValueError::new_err("Mismatched batch lengths in solve_endgame_v6_batch_states"));
    }
    let hero_sign: f32 = if hero_role == 0 { 1.0 } else { -1.0 };
    let res = py.allow_threads(|| {
        let tt = global_v6_tt();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut hands = [cards::EMPTY_CARDS; 3];
                let h_off = i * 45;
                hands[0].copy_from_slice(&hands_flat[h_off..h_off + 15]);
                hands[1].copy_from_slice(&hands_flat[h_off + 15..h_off + 30]);
                hands[2].copy_from_slice(&hands_flat[h_off + 30..h_off + 45]);
                let mut last_mv = cards::EMPTY_CARDS;
                last_mv.copy_from_slice(&last_moves_flat[i * 15..(i + 1) * 15]);
                let b0 = bombs[i].min(6);
                let st = endgame_v6::FastStateV6 {
                    hands,
                    turn: (turns[i] as usize) % 3,
                    last_move: last_mv,
                    passes: passes[i],
                    bomb_num: b0,
                };
                let mut budget = node_budget;
                if multiplier_aware {
                    let root_m = (1u32 << (b0 as u32)) as f32;
                    match endgame_v6::exact_ab_mult_shared_tt(&st, 34, -64, 64, &mut budget, tt) {
                        Some(v) => ((v as f32) * hero_sign) / root_m,
                        None => f32::NAN,
                    }
                } else {
                    match endgame_v6::exact_ab_shared_tt(&st, 36, &mut budget, tt) {
                        Some(v) => (v as f32) * hero_sign,
                        None => f32::NAN,
                    }
                }
            })
            .collect()
    });
    Ok(res)
}

/// 根据 15 维点数张数快速枚举所有合法宏动作（用于 PuB-MMD 公开 DAG 内部节点展开）
#[pyfunction]
fn legal_moves_from_counts(hand_15: Vec<u8>, last_move_15: Vec<u8>, passes: u8) -> PyResult<Vec<Vec<u16>>> {
    if hand_15.len() != 15 || last_move_15.len() != 15 {
        return Err(PyValueError::new_err("Expected 15-element rank count vectors"));
    }
    let mut h = cards::EMPTY_CARDS;
    let mut rv = cards::EMPTY_CARDS;
    h.copy_from_slice(&hand_15);
    if passes < 2 {
        rv.copy_from_slice(&last_move_15);
    }
    let mvs = rs_gen_legal(&h, &rv);
    Ok(mvs
        .into_iter()
        .map(|mv| counts_to_env_vec(&mv).into_iter().map(|x| x as u16).collect())
        .collect())
}

#[pymodule]
fn doudizhu_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DouDizhuEnv>()?;
    m.add_class::<VecDouDizhuEnv>()?;
    m.add_class::<VecFttEnvV6>()?;
    m.add_class::<FttSingleEnvV6>()?;
    m.add_class::<pimc::PimcWorldBatch>()?;
    m.add_function(wrap_pyfunction!(detect_move_type, m)?)?;
    m.add_function(wrap_pyfunction!(generate_legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(encode_play_move_134, m)?)?;
    m.add_function(wrap_pyfunction!(replay_teacher_game_v6, m)?)?;
    m.add_function(wrap_pyfunction!(solve_endgame_v6_batch_states, m)?)?;
    m.add_function(wrap_pyfunction!(legal_moves_from_counts, m)?)?;
    Ok(())
}
