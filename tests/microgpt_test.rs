//! A micro GPT in Rust, after Karpathy's microgpt (and its Python and Rust ports): a scalar autograd,
//! a one-layer GPT-2 style transformer (RMSNorm, no biases, ReLU) and Adam. It is research code for the
//! hunters' "brain" experiments and is not used by the game itself.
use worm_bot::microgpt::{train, Config, Gpt, Tape};

const TINY: Config = Config { vocab: 12, block: 6, n_embd: 16, n_head: 4, n_layer: 1 };

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn the_tape_differentiates_arithmetic() {
    let mut tape = Tape::new();
    let (a, b, c) = (tape.value(2.0), tape.value(3.0), tape.value(4.0));
    let product = tape.mul(a, b);
    let f = tape.add(product, c);
    assert!(close(tape.data(f), 10.0));
    tape.backward(f);
    assert!(close(tape.grad(a), 3.0) && close(tape.grad(b), 2.0) && close(tape.grad(c), 1.0));
}

#[test]
fn the_tape_differentiates_division_subtraction_and_negation() {
    let mut tape = Tape::new();
    let (a, b) = (tape.value(6.0), tape.value(4.0));
    let quotient = tape.div(a, b);
    let difference = tape.sub(quotient, a);
    let f = tape.neg(difference); // a - a/b
    tape.backward(f);
    assert!(close(tape.data(f), 6.0 - 1.5));
    assert!(close(tape.grad(a), 1.0 - 1.0 / 4.0), "{}", tape.grad(a));
    assert!(close(tape.grad(b), 6.0 / 16.0), "{}", tape.grad(b));
}

#[test]
fn the_tape_differentiates_pow_log_exp_and_relu() {
    let mut tape = Tape::new();
    let x = tape.value(1.5);
    let cube = tape.powf(x, 3.0);
    let logged = tape.log(x);
    let exped = tape.exp(x);
    let inside = tape.value(-2.0);
    let rectified = tape.relu(inside);
    let positive = tape.relu(x);
    let sum = tape.add(cube, logged);
    let sum = tape.add(sum, exped);
    let sum = tape.add(sum, rectified);
    let f = tape.add(sum, positive);
    tape.backward(f);
    let expected = 3.0 * 1.5f64.powi(2) + 1.0 / 1.5 + 1.5f64.exp() + 1.0;
    assert!(close(tape.grad(x), expected), "{} against {expected}", tape.grad(x));
    assert!(close(tape.grad(inside), 0.0), "a rectified negative passes no gradient");
}

#[test]
fn a_value_used_twice_gets_both_gradients() {
    let mut tape = Tape::new();
    let x = tape.value(3.0);
    let square = tape.mul(x, x);
    let f = tape.add(square, x);
    tape.backward(f);
    assert!(close(tape.grad(x), 2.0 * 3.0 + 1.0));
}

#[test]
fn scalar_helpers_match_the_value_forms() {
    let mut tape = Tape::new();
    let x = tape.value(2.0);
    let shifted = tape.add_f(x, 5.0);
    let scaled = tape.mul_f(shifted, 3.0);
    tape.backward(scaled);
    assert!(close(tape.data(scaled), 21.0) && close(tape.grad(x), 3.0));
}

#[test]
fn the_tape_can_be_cut_back_and_reused() {
    let mut tape = Tape::new();
    let kept = tape.value(1.0);
    let mark = tape.len();
    for _ in 0..3 {
        let x = tape.value(2.0);
        let y = tape.mul(x, kept);
        tape.backward(y);
        assert!(close(tape.grad(kept), 2.0));
        tape.truncate(mark);
        tape.zero_grads();
    }
    assert_eq!(tape.len(), mark);
}

#[test]
fn the_study_model_has_the_same_4208_parameters_as_the_python_one() {
    let study = Config { vocab: 31, block: 9, n_embd: 16, n_head: 4, n_layer: 1 };
    assert_eq!(Gpt::new(study, 1).param_count(), 4208);
}

#[test]
fn the_same_seed_gives_the_same_model_and_another_gives_a_different_one() {
    let (a, b, c) = (Gpt::new(TINY, 5), Gpt::new(TINY, 5), Gpt::new(TINY, 6));
    assert_eq!(a.params, b.params);
    assert_ne!(a.params, c.params);
    let spread = (a.params.iter().map(|p| p * p).sum::<f64>() / a.params.len() as f64).sqrt();
    assert!((spread - 0.08).abs() < 0.01, "weights start about 0.08 across: {spread}");
}

#[test]
fn the_loss_gradient_matches_numerical_gradients_for_every_kind_of_weight() {
    let model = Gpt::new(TINY, 3);
    let sequence = [0usize, 3, 5, 7, 9, 2, 0];
    let mut tape = Tape::new();
    let (_, gradient) = model.loss_and_grad(&sequence, &mut tape);
    assert_eq!(gradient.len(), model.param_count());
    // A spread of parameters across the embeddings, attention, MLP and output head.
    let step = model.param_count() / 40;
    let mut worst: f64 = 0.0;
    for index in (0..model.param_count()).step_by(step) {
        let mut up = model.clone();
        up.params[index] += 1e-5;
        let mut down = model.clone();
        down.params[index] -= 1e-5;
        let numeric = (up.loss(&sequence) - down.loss(&sequence)) / 2e-5;
        let analytic = gradient[index];
        worst = worst.max((analytic - numeric).abs() / (analytic.abs() + numeric.abs() + 1e-9));
    }
    assert!(worst < 1e-4, "worst relative gradient error {worst}");
}

#[test]
fn next_probs_is_a_distribution_and_agrees_with_the_training_loss() {
    let model = Gpt::new(TINY, 2);
    let probs = model.next_probs(&[0, 4]);
    assert_eq!(probs.len(), TINY.vocab);
    assert!(close(probs.iter().sum::<f64>(), 1.0));
    // Predicting token 7 after [0, 4] is the last of the two predictions in the sequence [0, 4, 7].
    let first = model.next_probs(&[0])[4];
    let second = probs[7];
    let expected = -(first.ln() + second.ln()) / 2.0;
    assert!((model.loss(&[0, 4, 7]) - expected).abs() < 1e-9, "{} against {expected}", model.loss(&[0, 4, 7]));
}

#[test]
fn training_drives_the_loss_down_on_a_toy_pattern() {
    let mut model = Gpt::new(TINY, 3);
    let patterns = vec![vec![0usize, 3, 5, 7, 9, 2, 0], vec![0, 4, 6, 8, 10, 2, 0]];
    let average = |model: &Gpt| patterns.iter().map(|p| model.loss(p)).sum::<f64>() / 2.0;
    let before = average(&model);
    let mut logged = Vec::new();
    train(&mut model, &patterns, 150, 0.01, 1, |step, loss| logged.push((step, loss)));
    let after = average(&model);
    assert!(before > 2.0, "{before}");
    assert!(after < 0.3, "{after}");
    assert!(!logged.is_empty() && logged.last().unwrap().0 == 150, "{logged:?}");
}

#[test]
fn a_model_saved_and_loaded_predicts_exactly_the_same() {
    let model = Gpt::new(TINY, 9);
    let loaded = Gpt::load(&model.save()).expect("loads");
    assert_eq!(loaded.config, model.config);
    // Written as decimal text, a weight may come back a last digit out, which makes no difference.
    assert_eq!(loaded.params.len(), model.params.len());
    assert!(loaded.params.iter().zip(&model.params).all(|(a, b)| (a - b).abs() < 1e-14));
    let (a, b) = (loaded.next_probs(&[0, 3]), model.next_probs(&[0, 3]));
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
}

#[test]
fn a_model_file_from_the_python_version_loads_into_the_same_places() {
    // The Python model saves its weights by name: wte, wpe, lm_head, then per layer q, k, v, o, fc1, fc2.
    let config = Config { vocab: 3, block: 2, n_embd: 4, n_head: 2, n_layer: 1 };
    let mut counter = 0.0;
    let mut matrix = |rows: usize, cols: usize| -> serde_json::Value {
        let m: Vec<Vec<f64>> = (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| {
                        counter += 1.0;
                        counter / 1000.0
                    })
                    .collect()
            })
            .collect();
        serde_json::json!(m)
    };
    let blob = serde_json::json!({
        "vocab": 3, "block": 2, "n_embd": 4, "n_head": 2, "n_layer": 1,
        "w": {
            "wte": matrix(3, 4), "wpe": matrix(2, 4), "lm_head": matrix(3, 4),
            "l0.q": matrix(4, 4), "l0.k": matrix(4, 4), "l0.v": matrix(4, 4), "l0.o": matrix(4, 4),
            "l0.fc1": matrix(16, 4), "l0.fc2": matrix(4, 16),
        }
    });
    let model = Gpt::from_python_json(&blob.to_string()).expect("loads");
    assert_eq!(model.config, config);
    assert_eq!(model.param_count(), 3 * 4 + 2 * 4 + 3 * 4 + 4 * 16 + 64 + 64);
    // The weights were numbered 0.001, 0.002, ... in that order, so each sits at its own position.
    for (index, value) in model.params.iter().enumerate() {
        assert!(close(*value, (index + 1) as f64 / 1000.0), "parameter {index} is {value}");
    }
}
