//! A micro GPT after Karpathy's microgpt (https://karpathy.github.io/2026/02/12/microgpt/): a scalar
//! autograd, a small GPT-2 style transformer (RMSNorm, no biases, ReLU, multi-head attention with a
//! KV cache) and Adam. Research code for the hunters' "brain" experiments (`research/brain/`), not
//! used by the game. This is a fresh implementation: the graph lives in flat arrays (a `Tape`), and
//! because every value is made from earlier ones, the backward pass is one sweep from the end with no
//! graph walk, which is far quicker than a graph of shared pointers.
use rand::{rngs::StdRng, Rng, SeedableRng};

const NONE: u32 = u32::MAX;

/// A handle to a value on a `Tape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V(u32);

/// The record of a calculation: each value, its gradient, which values it was made from and how
/// sensitive it is to each. Values can only be made from earlier ones.
#[derive(Default)]
pub struct Tape {
    data: Vec<f64>,
    grad: Vec<f64>,
    first: Vec<u32>,
    second: Vec<u32>,
    first_local: Vec<f64>,
    second_local: Vec<f64>,
}

impl Tape {
    pub fn new() -> Tape {
        Tape::default()
    }

    fn push(&mut self, data: f64, first: u32, first_local: f64, second: u32, second_local: f64) -> V {
        self.data.push(data);
        self.grad.push(0.0);
        self.first.push(first);
        self.second.push(second);
        self.first_local.push(first_local);
        self.second_local.push(second_local);
        V((self.data.len() - 1) as u32)
    }

    /// A new value that was not calculated from others (a weight, a constant).
    pub fn value(&mut self, x: f64) -> V {
        self.push(x, NONE, 0.0, NONE, 0.0)
    }

    pub fn data(&self, v: V) -> f64 {
        self.data[v.0 as usize]
    }

    pub fn grad(&self, v: V) -> f64 {
        self.grad[v.0 as usize]
    }

    /// How many values the tape holds.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Forget every value after the first `n`, keeping the earlier ones (such as the weights).
    pub fn truncate(&mut self, n: usize) {
        self.data.truncate(n);
        self.grad.truncate(n);
        self.first.truncate(n);
        self.second.truncate(n);
        self.first_local.truncate(n);
        self.second_local.truncate(n);
    }

    pub fn zero_grads(&mut self) {
        self.grad.iter_mut().for_each(|g| *g = 0.0);
    }

    fn unary(&mut self, a: V, data: f64, local: f64) -> V {
        self.push(data, a.0, local, NONE, 0.0)
    }

    pub fn add(&mut self, a: V, b: V) -> V {
        let data = self.data(a) + self.data(b);
        self.push(data, a.0, 1.0, b.0, 1.0)
    }

    pub fn sub(&mut self, a: V, b: V) -> V {
        let data = self.data(a) - self.data(b);
        self.push(data, a.0, 1.0, b.0, -1.0)
    }

    pub fn mul(&mut self, a: V, b: V) -> V {
        let (x, y) = (self.data(a), self.data(b));
        self.push(x * y, a.0, y, b.0, x)
    }

    pub fn div(&mut self, a: V, b: V) -> V {
        let (x, y) = (self.data(a), self.data(b));
        self.push(x / y, a.0, 1.0 / y, b.0, -x / (y * y))
    }

    pub fn neg(&mut self, a: V) -> V {
        let data = -self.data(a);
        self.unary(a, data, -1.0)
    }

    /// `a` plus the plain number `c`.
    pub fn add_f(&mut self, a: V, c: f64) -> V {
        let data = self.data(a) + c;
        self.unary(a, data, 1.0)
    }

    /// `a` times the plain number `c`.
    pub fn mul_f(&mut self, a: V, c: f64) -> V {
        let data = self.data(a) * c;
        self.unary(a, data, c)
    }

    pub fn powf(&mut self, a: V, exponent: f64) -> V {
        let x = self.data(a);
        self.unary(a, x.powf(exponent), exponent * x.powf(exponent - 1.0))
    }

    pub fn log(&mut self, a: V) -> V {
        let x = self.data(a);
        self.unary(a, x.ln(), 1.0 / x)
    }

    pub fn exp(&mut self, a: V) -> V {
        let e = self.data(a).exp();
        self.unary(a, e, e)
    }

    pub fn relu(&mut self, a: V) -> V {
        let x = self.data(a);
        self.unary(a, x.max(0.0), if x > 0.0 { 1.0 } else { 0.0 })
    }

    /// Fill in every value's gradient with respect to `root`. Each value was made from earlier ones,
    /// so going from the end back to the start visits every value after everything made from it.
    pub fn backward(&mut self, root: V) {
        let root = root.0 as usize;
        self.grad[root] = 1.0;
        for i in (0..=root).rev() {
            let g = self.grad[i];
            if g == 0.0 {
                continue;
            }
            if self.first[i] != NONE {
                self.grad[self.first[i] as usize] += self.first_local[i] * g;
            }
            if self.second[i] != NONE {
                self.grad[self.second[i] as usize] += self.second_local[i] * g;
            }
        }
    }
}

/// The shape of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    /// The longest context: how many tokens the model reads at once.
    pub block: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
}

/// Where each weight matrix starts in the flat list of parameters.
struct Layout {
    wte: usize,
    wpe: usize,
    lm_head: usize,
    layers: Vec<LayerAt>,
    total: usize,
}

struct LayerAt {
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    fc1: usize,
    fc2: usize,
}

impl Layout {
    /// The same order as the Python model: wte, wpe, lm_head, then per layer q, k, v, o, fc1, fc2.
    fn of(c: &Config) -> Layout {
        let mut at = 0;
        let mut take = |rows: usize, cols: usize| {
            let start = at;
            at += rows * cols;
            start
        };
        let wte = take(c.vocab, c.n_embd);
        let wpe = take(c.block, c.n_embd);
        let lm_head = take(c.vocab, c.n_embd);
        let layers = (0..c.n_layer)
            .map(|_| LayerAt {
                q: take(c.n_embd, c.n_embd),
                k: take(c.n_embd, c.n_embd),
                v: take(c.n_embd, c.n_embd),
                o: take(c.n_embd, c.n_embd),
                fc1: take(4 * c.n_embd, c.n_embd),
                fc2: take(c.n_embd, 4 * c.n_embd),
            })
            .collect();
        Layout { wte, wpe, lm_head, layers, total: at }
    }
}

#[derive(Clone)]
pub struct Gpt {
    pub config: Config,
    pub params: Vec<f64>,
}

/// A normal random number (Box-Muller).
fn gaussian(rng: &mut StdRng) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

impl Gpt {
    /// A model with weights drawn from a normal distribution 0.08 across, from `seed`.
    pub fn new(config: Config, seed: u64) -> Gpt {
        let mut rng = StdRng::seed_from_u64(seed);
        let total = Layout::of(&config).total;
        Gpt { config, params: (0..total).map(|_| 0.08 * gaussian(&mut rng)).collect() }
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// One token in, the model's score (logit) for every token that could come next out. `keys` and
    /// `values` hold what earlier positions made, per layer. The weights are the tape's first values.
    fn step(&self, tape: &mut Tape, layout: &Layout, token: usize, pos: usize, keys: &mut [Vec<Vec<V>>], values: &mut [Vec<Vec<V>>]) -> Vec<V> {
        let c = &self.config;
        let n = c.n_embd;
        let head_dim = n / c.n_head;
        let weight = |start: usize, row: usize, col: usize, cols: usize| V((start + row * cols + col) as u32);

        let mut x: Vec<V> = (0..n)
            .map(|i| {
                let t = weight(layout.wte, token, i, n);
                let p = weight(layout.wpe, pos, i, n);
                tape.add(t, p)
            })
            .collect();
        x = rmsnorm(tape, &x);
        for (layer, at) in layout.layers.iter().enumerate() {
            let residual = x.clone();
            let normed = rmsnorm(tape, &x);
            let q = linear(tape, &normed, at.q, n, n);
            let k = linear(tape, &normed, at.k, n, n);
            let v = linear(tape, &normed, at.v, n, n);
            keys[layer].push(k);
            values[layer].push(v);
            let mut attended = Vec::with_capacity(n);
            for head in 0..c.n_head {
                let (lo, hi) = (head * head_dim, (head + 1) * head_dim);
                let scores: Vec<V> = keys[layer]
                    .iter()
                    .map(|past| {
                        let mut dot = tape.mul(q[lo], past[lo]);
                        for d in lo + 1..hi {
                            let term = tape.mul(q[d], past[d]);
                            dot = tape.add(dot, term);
                        }
                        tape.mul_f(dot, 1.0 / (head_dim as f64).sqrt())
                    })
                    .collect();
                let weights = softmax(tape, &scores);
                for d in lo..hi {
                    let mut sum = tape.mul(weights[0], values[layer][0][d]);
                    for (w, past) in weights.iter().zip(&values[layer]).skip(1) {
                        let term = tape.mul(*w, past[d]);
                        sum = tape.add(sum, term);
                    }
                    attended.push(sum);
                }
            }
            let projected = linear(tape, &attended, at.o, n, n);
            x = projected.iter().zip(&residual).map(|(a, b)| tape.add(*a, *b)).collect();
            let residual = x.clone();
            let normed = rmsnorm(tape, &x);
            let hidden: Vec<V> = linear(tape, &normed, at.fc1, 4 * n, n).into_iter().map(|h| tape.relu(h)).collect();
            let out = linear(tape, &hidden, at.fc2, n, 4 * n);
            x = out.iter().zip(&residual).map(|(a, b)| tape.add(*a, *b)).collect();
        }
        linear(tape, &x, layout.lm_head, c.vocab, n)
    }

    /// Put the weights on a fresh tape, as its first values.
    fn load_weights(&self, tape: &mut Tape) {
        tape.truncate(0);
        for &p in &self.params {
            tape.value(p);
        }
    }

    fn mean_loss(&self, tape: &mut Tape, layout: &Layout, tokens: &[usize]) -> V {
        self.mean_loss_of_last(tape, layout, tokens, usize::MAX)
    }

    /// As `mean_loss`, but only the last `last` predictions count (the whole of `tokens` is still read as context).
    fn mean_loss_of_last(&self, tape: &mut Tape, layout: &Layout, tokens: &[usize], last: usize) -> V {
        let mut keys = vec![Vec::new(); self.config.n_layer];
        let mut values = vec![Vec::new(); self.config.n_layer];
        let n = self.config.block.min(tokens.len().saturating_sub(1));
        assert!(n > 0, "a sequence needs at least two tokens");
        let counted = last.min(n);
        let mut total: Option<V> = None;
        for pos in 0..n {
            let logits = self.step(tape, layout, tokens[pos], pos, &mut keys, &mut values);
            if pos + counted < n {
                continue;
            }
            let probs = softmax(tape, &logits);
            let log = tape.log(probs[tokens[pos + 1]]);
            let cost = tape.neg(log);
            total = Some(match total {
                None => cost,
                Some(sum) => tape.add(sum, cost),
            });
        }
        tape.mul_f(total.unwrap(), 1.0 / counted as f64)
    }

    /// As `loss_and_grad`, but scoring only the prediction of the last `last` tokens: for a model whose job is to answer one
    /// question at the end of a fixed prompt.
    pub fn loss_and_grad_of_last(&self, tokens: &[usize], last: usize, tape: &mut Tape) -> (f64, Vec<f64>) {
        self.load_weights(tape);
        let layout = Layout::of(&self.config);
        let loss = self.mean_loss_of_last(tape, &layout, tokens, last);
        tape.backward(loss);
        (tape.data(loss), tape.grad[..self.params.len()].to_vec())
    }

    /// The mean cross-entropy of predicting each token of `tokens` from the ones before it, and its
    /// gradient with respect to every parameter. `tape` is reused between calls to save allocating.
    pub fn loss_and_grad(&self, tokens: &[usize], tape: &mut Tape) -> (f64, Vec<f64>) {
        self.load_weights(tape);
        let layout = Layout::of(&self.config);
        let loss = self.mean_loss(tape, &layout, tokens);
        tape.backward(loss);
        (tape.data(loss), tape.grad[..self.params.len()].to_vec())
    }

    pub fn loss(&self, tokens: &[usize]) -> f64 {
        let mut tape = Tape::new();
        self.load_weights(&mut tape);
        let layout = Layout::of(&self.config);
        let loss = self.mean_loss(&mut tape, &layout, tokens);
        tape.data(loss)
    }

    /// The probability of every token that could follow `prefix`.
    pub fn next_probs(&self, prefix: &[usize]) -> Vec<f64> {
        assert!(!prefix.is_empty() && prefix.len() <= self.config.block, "the prefix must fit the context");
        let mut tape = Tape::new();
        self.load_weights(&mut tape);
        let layout = Layout::of(&self.config);
        let mut keys = vec![Vec::new(); self.config.n_layer];
        let mut values = vec![Vec::new(); self.config.n_layer];
        let mut logits = Vec::new();
        for (pos, &token) in prefix.iter().enumerate() {
            logits = self.step(&mut tape, &layout, token, pos, &mut keys, &mut values);
        }
        softmax(&mut tape, &logits).into_iter().map(|p| tape.data(p)).collect()
    }

    /// The model as JSON: its shape and its parameters in order.
    pub fn save(&self) -> String {
        let c = &self.config;
        serde_json::json!({
            "vocab": c.vocab, "block": c.block, "n_embd": c.n_embd, "n_head": c.n_head, "n_layer": c.n_layer,
            "params": self.params,
        })
        .to_string()
    }

    pub fn load(json: &str) -> Result<Gpt, String> {
        let blob: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let config = config_of(&blob)?;
        let params: Vec<f64> = blob["params"]
            .as_array()
            .ok_or("no params")?
            .iter()
            .map(|p| p.as_f64().ok_or_else(|| "a parameter is not a number".to_owned()))
            .collect::<Result<_, _>>()?;
        if params.len() != Layout::of(&config).total {
            return Err(format!("{} parameters, expected {}", params.len(), Layout::of(&config).total));
        }
        Ok(Gpt { config, params })
    }

    /// Read a model saved by `research/brain/microgpt.py`, which keeps its weights as named matrices.
    pub fn from_python_json(json: &str) -> Result<Gpt, String> {
        let blob: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let config = config_of(&blob)?;
        let mut names = vec!["wte".to_owned(), "wpe".to_owned(), "lm_head".to_owned()];
        for layer in 0..config.n_layer {
            for name in ["q", "k", "v", "o", "fc1", "fc2"] {
                names.push(format!("l{layer}.{name}"));
            }
        }
        let mut params = Vec::new();
        for name in &names {
            let rows = blob["w"][name].as_array().ok_or_else(|| format!("no matrix {name}"))?;
            for row in rows {
                for value in row.as_array().ok_or("a row is not a list")? {
                    params.push(value.as_f64().ok_or("a weight is not a number")?);
                }
            }
        }
        if params.len() != Layout::of(&config).total {
            return Err(format!("{} parameters, expected {}", params.len(), Layout::of(&config).total));
        }
        Ok(Gpt { config, params })
    }
}

fn config_of(blob: &serde_json::Value) -> Result<Config, String> {
    let get = |key: &str| blob[key].as_u64().map(|n| n as usize).ok_or_else(|| format!("no {key}"));
    Ok(Config { vocab: get("vocab")?, block: get("block")?, n_embd: get("n_embd")?, n_head: get("n_head")?, n_layer: get("n_layer")? })
}

/// `w x` for the matrix of `rows` by `cols` weights that starts at `start` among the tape's first values.
fn linear(tape: &mut Tape, x: &[V], start: usize, rows: usize, cols: usize) -> Vec<V> {
    (0..rows)
        .map(|r| {
            let mut sum = tape.mul(V((start + r * cols) as u32), x[0]);
            for c in 1..cols {
                let term = tape.mul(V((start + r * cols + c) as u32), x[c]);
                sum = tape.add(sum, term);
            }
            sum
        })
        .collect()
}

fn softmax(tape: &mut Tape, logits: &[V]) -> Vec<V> {
    let top = logits.iter().map(|&l| tape.data(l)).fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<V> = logits
        .iter()
        .map(|&l| {
            let shifted = tape.add_f(l, -top);
            tape.exp(shifted)
        })
        .collect();
    let mut total = exps[0];
    for &e in &exps[1..] {
        total = tape.add(total, e);
    }
    exps.into_iter().map(|e| tape.div(e, total)).collect()
}

fn rmsnorm(tape: &mut Tape, x: &[V]) -> Vec<V> {
    let mut sum = tape.mul(x[0], x[0]);
    for &xi in &x[1..] {
        let square = tape.mul(xi, xi);
        sum = tape.add(sum, square);
    }
    let mean = tape.mul_f(sum, 1.0 / x.len() as f64);
    let shifted = tape.add_f(mean, 1e-5);
    let scale = tape.powf(shifted, -0.5);
    x.iter().map(|&xi| tape.mul(xi, scale)).collect()
}

/// Adam on one sequence per step, the learning rate falling in a straight line to nothing. `report` is
/// given the step (counting from 1) and a smoothed loss every 500 steps and at the end.
pub fn train(model: &mut Gpt, sequences: &[Vec<usize>], steps: usize, lr: f64, seed: u64, mut report: impl FnMut(usize, f64)) {
    let (beta1, beta2, eps) = (0.85, 0.99, 1e-8);
    let mut rng = StdRng::seed_from_u64(seed);
    let count = model.params.len();
    let (mut m, mut v) = (vec![0.0; count], vec![0.0; count]);
    let mut tape = Tape::new();
    let mut running: Option<f64> = None;
    for step in 0..steps {
        let tokens = &sequences[rng.gen_range(0..sequences.len())];
        let (loss, gradient) = model.loss_and_grad(tokens, &mut tape);
        let rate = lr * (1.0 - step as f64 / steps as f64);
        let t = (step + 1) as f64;
        for i in 0..count {
            m[i] = beta1 * m[i] + (1.0 - beta1) * gradient[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * gradient[i] * gradient[i];
            let m_hat = m[i] / (1.0 - beta1.powf(t));
            let v_hat = v[i] / (1.0 - beta2.powf(t));
            model.params[i] -= rate * m_hat / (v_hat.sqrt() + eps);
        }
        running = Some(match running {
            None => loss,
            Some(r) => 0.98 * r + 0.02 * loss,
        });
        if (step + 1) % 500 == 0 || step + 1 == steps {
            report(step + 1, running.unwrap());
        }
    }
}
