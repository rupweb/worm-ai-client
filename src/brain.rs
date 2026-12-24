//! One small network that scores a direction from its measures, shared by every direction, plus a hand-written score.
use crate::sight::{features, Seen, DIRECTIONS, FEATURES};

pub const HIDDEN: usize = 8;
/// A score for the direction and a wish to boost.
pub const OUTPUTS: usize = 2;
pub const PARAMS: usize = FEATURES * HIDDEN + HIDDEN + HIDDEN * OUTPUTS + OUTPUTS;

/// The score before anything is bred: keep to clear ways, then food, away from bigger heads.
pub fn prior(row: &[f64; FEATURES]) -> f64 {
    let [clear, beside, near, far, bigger, smaller, turn, _, _, _, glitter, bigger_going, smaller_going, power] = *row;
    let blocked = 1.0 - clear;
    -8.0 * blocked * blocked - 2.0 * (1.0 - beside) * (1.0 - beside) + 1.5 * near + far - 3.0 * bigger + 0.2 * smaller - 0.2 * turn + 1.5 * glitter - 2.0 * bigger_going + 0.1 * smaller_going + 2.0 * power
}

/// Where to head, as a direction from the heading, and whether to boost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub direction: usize,
    pub boost: bool,
}

impl Move {
    pub fn angle(self, heading: f64) -> f64 {
        (heading + self.direction as f64 * 360.0 / DIRECTIONS as f64).rem_euclid(360.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brain {
    weights: Vec<f64>,
}

impl Brain {
    /// The hand-written score alone.
    pub fn unbred() -> Brain {
        Brain { weights: vec![0.0; PARAMS] }
    }

    pub fn new(weights: Vec<f64>) -> Result<Brain, String> {
        if weights.len() != PARAMS {
            return Err(format!("{} weights where the brain has {PARAMS}", weights.len()));
        }
        if !weights.iter().all(|w| w.is_finite()) {
            return Err("a weight is not a number".to_owned());
        }
        Ok(Brain { weights })
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn save(&self) -> String {
        serde_json::json!({ "evolved": 1, "weights": self.weights }).to_string()
    }

    pub fn load(json: &str) -> Result<Brain, String> {
        let blob: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let list = blob["weights"].as_array().ok_or("no weights")?;
        Brain::new(list.iter().map(|w| w.as_f64().unwrap_or(f64::NAN)).collect())
    }

    /// The network's score and boost wish for one direction.
    pub fn network(&self, row: &[f64; FEATURES]) -> [f64; OUTPUTS] {
        let (into, rest) = self.weights.split_at(FEATURES * HIDDEN);
        let (bias, rest) = rest.split_at(HIDDEN);
        let (out, out_bias) = rest.split_at(HIDDEN * OUTPUTS);
        let mut result = [out_bias[0], out_bias[1]];
        for h in 0..HIDDEN {
            let sum: f64 = (0..FEATURES).map(|f| into[h * FEATURES + f] * row[f]).sum::<f64>() + bias[h];
            let value = sum.tanh();
            for o in 0..OUTPUTS {
                result[o] += out[o * HIDDEN + h] * value;
            }
        }
        result
    }

    pub fn choose(&self, seen: &Seen) -> Move {
        let rows = features(seen);
        let mut best = (f64::NEG_INFINITY, Move { direction: 0, boost: false });
        for (direction, row) in rows.iter().enumerate() {
            let [score, boost] = self.network(row);
            let total = prior(row) + score;
            if total > best.0 {
                best = (total, Move { direction, boost: boost > 0.5 });
            }
        }
        best.1
    }
}
