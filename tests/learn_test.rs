//! Learning from every move.
use worm_bot::brain::{Brain, PARAMS};
use worm_bot::learn::{Learner, BATCH};
use worm_bot::sight::{features, Seen, DIRECTIONS, FEATURES};

fn open_ground() -> Seen {
    Seen { heading: 0.0, size: 16, half_width: 4.0, ..Seen::default() }
}

#[test]
fn it_starts_as_the_brain_it_was_given() {
    let learner = Learner::new(Brain::unbred(), 1);
    let mut seen = open_ground();
    seen.glitter.push((0.0, 150.0));
    assert_eq!(learner.brain().choose(&seen), Brain::unbred().choose(&seen));
    assert_eq!(learner.updates(), 0);
}

#[test]
fn it_learns_to_do_more_of_what_paid() {
    // Food to the left and to the right; only going right pays.
    let mut seen = open_ground();
    seen.food.push((0.0, 150.0, 2.0));
    seen.food.push((0.0, -150.0, 2.0));
    let rows = features(&seen);
    let right = DIRECTIONS / 4;
    let left = DIRECTIONS - right;
    // The two look alike to the bot but for how far round each is, so what it learns here is to prefer what it saw paid.
    let mut bigger = open_ground();
    bigger.glitter.push((0.0, 150.0));
    let rows = if rows[right] == rows[left] { features(&bigger) } else { rows };
    let mut learner = Learner::new(Brain::unbred(), 7);
    let before = learner.chances(&rows)[right];
    for _ in 0..BATCH * 200 {
        let chosen = learner.act(&rows);
        learner.reward(if chosen.direction == right { 1.0 } else { 0.0 });
        learner.died();
    }
    assert!(learner.updates() >= 30);
    assert!(before < 0.6 && learner.chances(&rows)[right] > 0.85, "{} from {before}", learner.chances(&rows)[right]);
}

#[test]
fn a_move_that_led_to_death_later_is_done_less() {
    let mut seen = open_ground();
    seen.glitter.push((0.0, 150.0));
    let rows = features(&seen);
    let right = DIRECTIONS / 4;
    let mut learner = Learner::new(Brain::unbred(), 3);
    let before = learner.chances(&rows)[right];
    for _ in 0..BATCH * 200 {
        let first = learner.act(&rows);
        learner.reward(0.0);
        learner.act(&rows);
        learner.reward(if first.direction == right { -2.0 } else { 0.0 });
        learner.died();
    }
    assert!(learner.chances(&rows)[right] < before * 0.6, "{} from {before}", learner.chances(&rows)[right]);
}

#[test]
fn what_it_has_learned_survives_a_save() {
    let mut learner = Learner::new(Brain::unbred(), 5);
    let rows = features(&open_ground());
    for _ in 0..BATCH + 1 {
        learner.act(&rows);
        learner.reward(0.5);
    }
    let again = Learner::load(&learner.save(), 5).unwrap();
    assert_eq!(again.updates(), learner.updates());
    for (a, b) in again.brain().weights().iter().zip(learner.brain().weights()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn a_bred_brain_file_is_somewhere_to_start() {
    let bred = Brain::new((0..PARAMS).map(|i| (i % 7) as f64 / 10.0).collect()).unwrap();
    let learner = Learner::load(&bred.save(), 1).unwrap();
    assert_eq!(learner.brain(), bred);
}

#[test]
fn a_learning_bot_mostly_takes_the_move_it_rates_highest() {
    let mut rows = [[0.0; FEATURES]; DIRECTIONS];
    for row in &mut rows {
        row[0] = 1.0; // clear
        row[1] = 1.0; // and clear either side
    }
    rows[3][2] = 0.2; // a little food close by
    let chance = Learner::new(Brain::unbred(), 1).chances(&rows)[3];
    assert!(chance > 0.8, "takes the better way only {chance:.2} of the time");
}

#[test]
fn a_learner_that_is_not_learning_stays_as_it_was() {
    let mut learner = Learner::new(Brain::unbred(), 1);
    learner.learning = false;
    let start = learner.brain();
    let rows = [[0.5; FEATURES]; DIRECTIONS];
    for i in 0..BATCH * 3 {
        learner.act(&rows);
        learner.reward(if i % 3 == 0 { 1.0 } else { 0.0 });
    }
    assert_eq!(learner.brain(), start);
    assert_eq!(learner.updates(), 0);
}
