//! Rayon 多核并行向量化环境：同时推进 N 桌斗地主并零拷贝导出训练特征

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::endgame::solve_exact_oracle_dd;
use crate::game::{Action, DouDizhuGame, GameConfig, Phase};
use crate::obs::{
    encode_action, encode_game_state, encode_game_state_v5_into, ACT_FEAT_DIM, OBS_BELIEF_DIM,
    OBS_HIST_DIM, OBS_ORACLE_DIM, OBS_PLANES_DIM, OBS_SCALAR_DIM, OBS_V5_PLANES_DIM,
    OBS_V5_SCALAR_DIM,
};

pub struct BatchObs {
    pub planes: Vec<f32>,
    pub scalars: Vec<f32>,
    pub history: Vec<f32>,
    pub oracle: Vec<f32>,
    pub belief: Vec<f32>,
    pub act_feats: Vec<f32>,
    pub act_counts: Vec<i32>,
    pub acting_seats: Vec<i32>,
    pub phases: Vec<i32>,
}

pub struct BatchStepResult {
    pub dones: Vec<u8>,
    /// 展平为 [num_envs * 3]，仅 done==1 时有效
    pub seat_scores: Vec<f32>,
    /// 1=地主胜, -1=农民胜, 0=流局或未结束
    pub winners: Vec<i8>,
    pub is_draws: Vec<u8>,
}

pub struct VecGamePool {
    pub games: Vec<DouDizhuGame>,
    pub rngs: Vec<SmallRng>,
    pub cached_actions: Vec<Vec<Action>>,
    pub fixed_landlord_ratio: f32,
    // 持久化零分配 v5 连续平铺缓冲（Rayon 直接 par_chunks_mut 原位写入）
    pub v5_planes: Vec<f32>,
    pub v5_scalars: Vec<f32>,
    pub v5_history: Vec<f32>,
    pub v5_oracle: Vec<f32>,
    pub v5_belief: Vec<f32>,
    pub v5_act_feats: Vec<f32>,
    pub v5_act_counts: Vec<i32>,
    pub v5_acting_seats: Vec<i32>,
    pub v5_phases: Vec<i32>,
    pub v5_exact_v: Vec<f32>,
}

impl VecGamePool {
    pub fn new(num_envs: usize, config: GameConfig, seed: u64) -> Self {
        Self::new_with_regime(num_envs, config, seed, 0.0)
    }

    pub fn new_with_regime(
        num_envs: usize,
        config: GameConfig,
        seed: u64,
        fixed_landlord_ratio: f32,
    ) -> Self {
        let mut games = Vec::with_capacity(num_envs);
        let mut rngs = Vec::with_capacity(num_envs);
        let mut cached_actions = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((i as u64 + 1) * 0x9E3779B97F4A7C15),
            );
            let mut g = DouDizhuGame::new(config);
            if fixed_landlord_ratio > 0.0 && rng.random::<f32>() < fixed_landlord_ratio {
                g.reset_fixed_landlord(&mut rng);
            } else {
                g.reset_random(&mut rng);
            }
            let acts = g.legal_actions();
            games.push(g);
            rngs.push(rng);
            cached_actions.push(acts);
        }
        Self {
            games,
            rngs,
            cached_actions,
            fixed_landlord_ratio,
            v5_planes: vec![0.0; num_envs * OBS_V5_PLANES_DIM],
            v5_scalars: vec![0.0; num_envs * OBS_V5_SCALAR_DIM],
            v5_history: vec![0.0; num_envs * OBS_HIST_DIM],
            v5_oracle: vec![0.0; num_envs * OBS_ORACLE_DIM],
            v5_belief: vec![0.0; num_envs * OBS_BELIEF_DIM],
            v5_act_feats: Vec::with_capacity(num_envs * 16 * ACT_FEAT_DIM),
            v5_act_counts: vec![0; num_envs],
            v5_acting_seats: vec![0; num_envs],
            v5_phases: vec![0; num_envs],
            v5_exact_v: vec![f32::NAN; num_envs],
        }
    }

    /// HyperDou v5 零分配全核并行观测编码 + 可选闲置 CPU 精确残局双明牌求解（训练期 Oracle Critic 免费标签）
    pub fn fill_batch_obs_v5(&mut self, solve_endgame_cards: u8, solve_node_budget: usize) {
        let n = self.games.len();
        let mut total_acts = 0usize;
        for i in 0..n {
            let c = self.cached_actions[i].len();
            self.v5_act_counts[i] = c as i32;
            self.v5_acting_seats[i] = self.games[i].acting_seat() as i32;
            self.v5_phases[i] = self.games[i].phase as i32;
            total_acts += c;
        }

        // 确保动作特征平铺缓冲容量足够（预热后零 realloc）
        let need_af = total_acts * ACT_FEAT_DIM;
        if self.v5_act_feats.len() < need_af {
            self.v5_act_feats.resize(need_af, 0.0);
        } else {
            self.v5_act_feats.truncate(need_af);
        }

        // 100% Safe Rust 切分变长互斥动作切片，实现 Rayon 全并行零分配直写
        let mut act_slices: Vec<&mut [f32]> = Vec::with_capacity(n);
        {
            let mut rem = self.v5_act_feats.as_mut_slice();
            for i in 0..n {
                let len = (self.v5_act_counts[i] as usize) * ACT_FEAT_DIM;
                let (head, tail) = rem.split_at_mut(len);
                act_slices.push(head);
                rem = tail;
            }
        }

        let games = &self.games;
        let cached = &self.cached_actions;
        self.v5_planes
            .par_chunks_mut(OBS_V5_PLANES_DIM)
            .zip(self.v5_scalars.par_chunks_mut(OBS_V5_SCALAR_DIM))
            .zip(self.v5_history.par_chunks_mut(OBS_HIST_DIM))
            .zip(self.v5_oracle.par_chunks_mut(OBS_ORACLE_DIM))
            .zip(self.v5_belief.par_chunks_mut(OBS_BELIEF_DIM))
            .zip(self.v5_exact_v.par_iter_mut())
            .zip(act_slices.into_par_iter())
            .enumerate()
            .for_each(
                |(i, ((((((p_sl, s_sl), h_sl), o_sl), b_sl), ev_slot), af_sl))| {
                    let g = &games[i];
                    encode_game_state_v5_into(g, p_sl, s_sl, h_sl, o_sl, b_sl);

                    // 写入全部合法动作特征
                    let hand = &g.seat_hands[g.acting_seat()];
                    let acts = &cached[i];
                    let mut tmp = Vec::with_capacity(ACT_FEAT_DIM);
                    for (k, a) in acts.iter().enumerate() {
                        tmp.clear();
                        encode_action(a, hand, &mut tmp);
                        af_sl[k * ACT_FEAT_DIM..(k + 1) * ACT_FEAT_DIM].copy_from_slice(&tmp);
                    }

                    // 可选：用闲置 CPU 多核在残局直接求数学精确双明牌真值（训练期 Oracle Critic 专用）
                    if solve_endgame_cards > 0 && solve_node_budget > 0 {
                        *ev_slot =
                            solve_exact_oracle_dd(g, solve_endgame_cards, 28, solve_node_budget);
                    } else {
                        *ev_slot = f32::NAN;
                    }
                },
            );
    }

    /// 并行编码全部 N 桌的观测特征与合法动作矩阵
    pub fn get_batch_obs(&self) -> BatchObs {
        let n = self.games.len();
        let per_env: Vec<_> = self
            .games
            .par_iter()
            .zip(self.cached_actions.par_iter())
            .map(|(game, acts)| {
                let mut planes = Vec::with_capacity(OBS_PLANES_DIM);
                let mut scalars = Vec::with_capacity(OBS_SCALAR_DIM);
                let mut hist = Vec::with_capacity(OBS_HIST_DIM);
                let mut oracle = Vec::with_capacity(OBS_ORACLE_DIM);
                let mut belief = Vec::with_capacity(OBS_BELIEF_DIM);
                encode_game_state(
                    game,
                    &mut planes,
                    &mut scalars,
                    &mut hist,
                    &mut oracle,
                    &mut belief,
                );
                let hand = &game.seat_hands[game.acting_seat()];
                let mut act_feats = Vec::with_capacity(acts.len() * ACT_FEAT_DIM);
                for a in acts {
                    encode_action(a, hand, &mut act_feats);
                }
                (
                    planes,
                    scalars,
                    hist,
                    oracle,
                    belief,
                    act_feats,
                    acts.len() as i32,
                    game.acting_seat() as i32,
                    game.phase as i32,
                )
            })
            .collect();

        let total_acts: usize = per_env.iter().map(|x| x.6 as usize).sum();
        let mut planes = Vec::with_capacity(n * OBS_PLANES_DIM);
        let mut scalars = Vec::with_capacity(n * OBS_SCALAR_DIM);
        let mut history = Vec::with_capacity(n * OBS_HIST_DIM);
        let mut oracle = Vec::with_capacity(n * OBS_ORACLE_DIM);
        let mut belief = Vec::with_capacity(n * OBS_BELIEF_DIM);
        let mut act_feats = Vec::with_capacity(total_acts * ACT_FEAT_DIM);
        let mut act_counts = Vec::with_capacity(n);
        let mut acting_seats = Vec::with_capacity(n);
        let mut phases = Vec::with_capacity(n);

        for (p, s, h, o, b, af, ac, seat, ph) in per_env {
            planes.extend_from_slice(&p);
            scalars.extend_from_slice(&s);
            history.extend_from_slice(&h);
            oracle.extend_from_slice(&o);
            belief.extend_from_slice(&b);
            act_feats.extend_from_slice(&af);
            act_counts.push(ac);
            acting_seats.push(seat);
            phases.push(ph);
        }

        BatchObs {
            planes,
            scalars,
            history,
            oracle,
            belief,
            act_feats,
            act_counts,
            acting_seats,
            phases,
        }
    }

    /// 并行执行每个环境选中的动作下标；完局自动重置并缓存下一轮合法动作
    pub fn step_batch(&mut self, action_indices: &[usize]) -> Result<BatchStepResult, String> {
        let n = self.games.len();
        if action_indices.len() != n {
            return Err(format!(
                "Expected {} action indices, got {}",
                n,
                action_indices.len()
            ));
        }

        let fixed_ratio = self.fixed_landlord_ratio;
        let per_env: Vec<Result<(u8, [f32; 3], i8, u8), String>> = self
            .games
            .par_iter_mut()
            .zip(self.rngs.par_iter_mut())
            .zip(self.cached_actions.par_iter_mut())
            .zip(action_indices.par_iter())
            .map(|(((game, rng), acts), &aidx)| {
                let act = *acts
                    .get(aidx)
                    .ok_or_else(|| format!("Action index {} out of bounds ({})", aidx, acts.len()))?;
                game.step(act)?;
                if game.phase == Phase::Over {
                    let scores = game.seat_scores;
                    let is_draw = if game.is_draw { 1u8 } else { 0u8 };
                    let winner = match game.landlord_won {
                        Some(true) => 1i8,
                        Some(false) => -1i8,
                        None => 0i8,
                    };
                    if fixed_ratio > 0.0 && rng.random::<f32>() < fixed_ratio {
                        game.reset_fixed_landlord(rng);
                    } else {
                        game.reset_random(rng);
                    }
                    *acts = game.legal_actions();
                    Ok((1u8, scores, winner, is_draw))
                } else {
                    *acts = game.legal_actions();
                    Ok((0u8, [0.0; 3], 0i8, 0u8))
                }
            })
            .collect();

        let mut dones = Vec::with_capacity(n);
        let mut seat_scores = Vec::with_capacity(n * 3);
        let mut winners = Vec::with_capacity(n);
        let mut is_draws = Vec::with_capacity(n);

        for res in per_env {
            let (d, sc, w, dr) = res?;
            dones.push(d);
            seat_scores.extend_from_slice(&sc);
            winners.push(w);
            is_draws.push(dr);
        }

        Ok(BatchStepResult {
            dones,
            seat_scores,
            winners,
            is_draws,
        })
    }

    /// 并行推进全部 N 桌各 `steps_per_env` 步（随机合法动作，结束自动重开）
    pub fn rollout_random_parallel(&mut self, steps_per_env: usize) -> (u64, u64, u64) {
        let results: Vec<(u64, u64, u64)> = self
            .games
            .par_iter_mut()
            .zip(self.rngs.par_iter_mut())
            .map(|(game, rng)| {
                let mut steps = 0u64;
                let mut episodes = 0u64;
                let mut draws = 0u64;
                for _ in 0..steps_per_env {
                    if game.phase == Phase::Over {
                        game.reset_random(rng);
                    }
                    let actions = game.legal_actions();
                    let idx = rng.random_range(0..actions.len());
                    game.step(actions[idx]).unwrap();
                    steps += 1;
                    if game.phase == Phase::Over {
                        episodes += 1;
                        if game.is_draw {
                            draws += 1;
                        }
                    }
                }
                (steps, episodes, draws)
            })
            .collect();

        // 同步刷新 cached_actions
        for (g, acts) in self.games.iter().zip(self.cached_actions.iter_mut()) {
            *acts = g.legal_actions();
        }

        let mut total_steps = 0;
        let mut total_eps = 0;
        let mut total_draws = 0;
        for (s, e, d) in results {
            total_steps += s;
            total_eps += e;
            total_draws += d;
        }
        (total_steps, total_eps, total_draws)
    }
}
