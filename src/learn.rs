//! Learning from every move (an actor-critic). The brain's scores become chances of going each way; a second small network
//! guesses how well things will turn out from here; a move that turned out better than guessed is made more likely, and one
//! that turned out worse, less.
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::brain::{prior, Brain, Move, HIDDEN, OUTPUTS, PARAMS};
use crate::sight::{Ring, DIRECTIONS, FEATURES};

/// Moves between updates.
pub const BATCH: usize = 256;
/// How much a reward one move later is worth: at 8 moves a second, about six seconds' view ahead.
const DISCOUNT: f64 = 0.98;
const TRACE: f64 = 0.95;
/// Smaller keeps closer to the highest score.
const TEMPERATURE: f64 = 0.05;
/// Keeps it trying other things.
const EXPLORE: f64 = 0.01;
const BOOST_SHARPNESS: f64 = 8.0;
const BRAIN_RATE: f64 = 0.002;
const CRITIC_RATE: f64 = 0.01;
const MOST_WEIGHT: f64 = 20.0;

/// The mean and the most of each measure over the directions.
const STATE: usize = FEATURES * 2;
const CRITIC: usize = STATE * HIDDEN + HIDDEN + HIDDEN + 1;

struct Step {
    rows: Ring,
    chosen: Move,
    reward: f64,
    ended: bool,
}

struct Adam {
    mean: Vec<f64>,
    square: Vec<f64>,
    steps: i32,
}

impl Adam {
    fn new(n: usize) -> Adam {
        Adam { mean: vec![0.0; n], square: vec![0.0; n], steps: 0 }
    }

    fn descend(&mut self, weights: &mut [f64], gradient: &[f64], rate: f64) {
        self.steps += 1;
        for i in 0..weights.len() {
            self.mean[i] = 0.9 * self.mean[i] + 0.1 * gradient[i];
            self.square[i] = 0.99 * self.square[i] + 0.01 * gradient[i] * gradient[i];
            let mean = self.mean[i] / (1.0 - 0.9f64.powi(self.steps));
            let square = self.square[i] / (1.0 - 0.99f64.powi(self.steps));
            weights[i] = (weights[i] - rate * mean / (square.sqrt() + 1e-8)).clamp(-MOST_WEIGHT, MOST_WEIGHT);
        }
    }
}

pub struct Learner {
    /// Off to play on without changing, to compare with.
    pub learning: bool,
    weights: Vec<f64>,
    critic: Vec<f64>,
    brain_adam: Adam,
    critic_adam: Adam,
    steps: Vec<Step>,
    updates: u64,
    rng: StdRng,
}

fn summary(rows: &Ring) -> [f64; STATE] {
    let mut state = [0.0; STATE];
    for f in 0..FEATURES {
        state[f] = rows.iter().map(|row| row[f]).sum::<f64>() / DIRECTIONS as f64;
        state[FEATURES + f] = rows.iter().map(|row| row[f]).fold(f64::NEG_INFINITY, f64::max);
    }
    state
}

impl Learner {
    pub fn new(start: Brain, seed: u64) -> Learner {
        let mut rng = StdRng::seed_from_u64(seed);
        let critic = (0..CRITIC).map(|_| rng.gen_range(-0.1..0.1)).collect();
        let mut weights = start.weights().to_vec();
        if weights.iter().all(|w| *w == 0.0) {
            // All zeros never change: nothing reaches the middle units. Random weights into them, and none out of them, play
            // the same and can learn.
            for w in &mut weights[..FEATURES * HIDDEN + HIDDEN] {
                *w = rng.gen_range(-0.5..0.5);
            }
        }
        Learner {
            learning: true,
            weights,
            critic,
            brain_adam: Adam::new(PARAMS),
            critic_adam: Adam::new(CRITIC),
            steps: Vec::new(),
            updates: 0,
            rng,
        }
    }

    /// From what `save` wrote, or from a bred brain's file.
    pub fn load(json: &str, seed: u64) -> Result<Learner, String> {
        let blob: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let mut learner = Learner::new(Brain::load(json)?, seed);
        if let Some(list) = blob["critic"].as_array() {
            let critic: Vec<f64> = list.iter().filter_map(|v| v.as_f64()).filter(|v| v.is_finite()).collect();
            if critic.len() == CRITIC {
                learner.critic = critic;
            }
        }
        learner.updates = blob["updates"].as_u64().unwrap_or(0);
        Ok(learner)
    }

    pub fn save(&self) -> String {
        serde_json::json!({ "evolved": 1, "weights": self.weights, "critic": self.critic, "updates": self.updates }).to_string()
    }

    /// The brain as it stands.
    pub fn brain(&self) -> Brain {
        Brain::new(self.weights.clone()).expect("clamped weights")
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// The network for one direction: its middle units and its outputs.
    fn forward(&self, row: &[f64; FEATURES]) -> ([f64; HIDDEN], [f64; OUTPUTS]) {
        let w = &self.weights;
        let out_at = FEATURES * HIDDEN + HIDDEN;
        let mut hidden = [0.0; HIDDEN];
        let mut out = [w[PARAMS - 2], w[PARAMS - 1]];
        for h in 0..HIDDEN {
            let sum: f64 = (0..FEATURES).map(|f| w[h * FEATURES + f] * row[f]).sum::<f64>() + w[FEATURES * HIDDEN + h];
            hidden[h] = sum.tanh();
            for o in 0..OUTPUTS {
                out[o] += w[out_at + o * HIDDEN + h] * hidden[h];
            }
        }
        (hidden, out)
    }

    /// The chance of going each way from here.
    pub fn chances(&self, rows: &Ring) -> [f64; DIRECTIONS] {
        let mut scores = [0.0; DIRECTIONS];
        for (d, row) in rows.iter().enumerate() {
            scores[d] = (prior(row) + self.forward(row).1[0]) / TEMPERATURE;
        }
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for score in scores.iter_mut() {
            *score = (*score - top).exp();
            total += *score;
        }
        scores.map(|s| s / total)
    }

    fn boost_chance(out: f64) -> f64 {
        1.0 / (1.0 + (-(out - 0.5) * BOOST_SHARPNESS).exp())
    }

    /// Choose a move, sometimes not the likeliest, and remember it.
    pub fn act(&mut self, rows: &Ring) -> Move {
        if self.steps.len() > BATCH {
            if self.learning {
                self.update();
            } else {
                self.steps.clear();
            }
        }
        let chances = self.chances(rows);
        let mut at: f64 = self.rng.gen();
        let mut direction = DIRECTIONS - 1;
        for (d, chance) in chances.iter().enumerate() {
            if at < *chance {
                direction = d;
                break;
            }
            at -= chance;
        }
        let boost = self.rng.gen::<f64>() < Self::boost_chance(self.forward(&rows[direction]).1[1]);
        let chosen = Move { direction, boost };
        self.steps.push(Step { rows: *rows, chosen, reward: 0.0, ended: false });
        chosen
    }

    /// What came of the latest move so far.
    pub fn reward(&mut self, reward: f64) {
        if let Some(step) = self.steps.last_mut() {
            if !step.ended {
                step.reward += reward;
            }
        }
    }

    /// The life is over: nothing after the latest move is to its credit.
    pub fn died(&mut self) {
        if let Some(step) = self.steps.last_mut() {
            step.ended = true;
        }
    }

    fn value(&self, state: &[f64; STATE]) -> ([f64; HIDDEN], f64) {
        let w = &self.critic;
        let mut hidden = [0.0; HIDDEN];
        let mut value = w[CRITIC - 1];
        for h in 0..HIDDEN {
            let sum: f64 = (0..STATE).map(|i| w[h * STATE + i] * state[i]).sum::<f64>() + w[STATE * HIDDEN + h];
            hidden[h] = sum.tanh();
            value += w[STATE * HIDDEN + HIDDEN + h] * hidden[h];
        }
        (hidden, value)
    }

    /// Learn from every move but the latest, whose outcome is still to come.
    fn update(&mut self) {
        let steps: Vec<Step> = self.steps.drain(..self.steps.len() - 1).collect();
        let states: Vec<[f64; STATE]> = steps.iter().map(|s| summary(&s.rows)).collect();
        let values: Vec<f64> = states.iter().map(|s| self.value(s).1).collect();
        // How much better each move turned out than was guessed.
        let mut better = vec![0.0; steps.len()];
        let mut next_value = self.value(&summary(&self.steps[0].rows)).1;
        let mut carried = 0.0;
        for i in (0..steps.len()).rev() {
            let goes_on = if steps[i].ended { 0.0 } else { 1.0 };
            let surprise = steps[i].reward + DISCOUNT * next_value * goes_on - values[i];
            carried = surprise + DISCOUNT * TRACE * goes_on * carried;
            better[i] = carried;
            next_value = values[i];
        }
        let n = steps.len() as f64;
        let mean = better.iter().sum::<f64>() / n;
        let spread = (better.iter().map(|b| (b - mean) * (b - mean)).sum::<f64>() / n).sqrt().max(0.1);

        let mut brain_gradient = vec![0.0; PARAMS];
        let mut critic_gradient = vec![0.0; CRITIC];
        for (i, step) in steps.iter().enumerate() {
            // The critic: towards how it did turn out.
            let (hidden, value) = self.value(&states[i]);
            let off = (value - (values[i] + better[i])) / n;
            critic_gradient[CRITIC - 1] += off;
            for h in 0..HIDDEN {
                critic_gradient[STATE * HIDDEN + HIDDEN + h] += off * hidden[h];
                let back = off * self.critic[STATE * HIDDEN + HIDDEN + h] * (1.0 - hidden[h] * hidden[h]);
                critic_gradient[STATE * HIDDEN + h] += back;
                for f in 0..STATE {
                    critic_gradient[h * STATE + f] += back * states[i][f];
                }
            }
            // The brain.
            let weight = (better[i] - mean) / spread;
            let chances = self.chances(&step.rows);
            let entropy: f64 = -chances.iter().filter(|c| **c > 0.0).map(|c| c * c.ln()).sum::<f64>();
            for (d, row) in step.rows.iter().enumerate() {
                let taken = if d == step.chosen.direction { 1.0 } else { 0.0 };
                let score = (-weight * (taken - chances[d]) + EXPLORE * chances[d] * (chances[d].max(1e-12).ln() + entropy)) / TEMPERATURE / n;
                let (hidden, out) = self.forward(row);
                let boost = if d == step.chosen.direction {
                    let wanted = if step.chosen.boost { 1.0 } else { 0.0 };
                    -weight * (wanted - Self::boost_chance(out[1])) * BOOST_SHARPNESS / n
                } else {
                    0.0
                };
                self.back(row, &hidden, [score, boost], &mut brain_gradient);
            }
        }
        self.brain_adam.descend(&mut self.weights, &brain_gradient, BRAIN_RATE);
        self.critic_adam.descend(&mut self.critic, &critic_gradient, CRITIC_RATE);
        self.updates += 1;
    }

    /// Add to `gradient` what a change of `wanted` at the two outputs asks of each weight.
    fn back(&self, row: &[f64; FEATURES], hidden: &[f64; HIDDEN], wanted: [f64; OUTPUTS], gradient: &mut [f64]) {
        let out_at = FEATURES * HIDDEN + HIDDEN;
        for o in 0..OUTPUTS {
            gradient[PARAMS - OUTPUTS + o] += wanted[o];
        }
        for h in 0..HIDDEN {
            let mut back = 0.0;
            for o in 0..OUTPUTS {
                gradient[out_at + o * HIDDEN + h] += wanted[o] * hidden[h];
                back += wanted[o] * self.weights[out_at + o * HIDDEN + h];
            }
            back *= 1.0 - hidden[h] * hidden[h];
            gradient[FEATURES * HIDDEN + h] += back;
            for f in 0..FEATURES {
                gradient[h * FEATURES + f] += back * row[f];
            }
        }
    }
}
