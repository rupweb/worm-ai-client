//! Playing one snake: messages in, messages out. Every `RULE_EVERY`th life is played by the fixed hand-written score alone,
//! so there is always something to compare the learner with, in the same world.
use crate::brain::{Brain, Move};
use crate::learn::Learner;
use crate::sight::{features, Seen, LEAD_SECONDS, LOOK};
use crate::wire::{self, delta, Message, Snapshot};

/// Snapshots between moves.
const DECIDE_EVERY: u32 = 2;
pub const RULE_EVERY: u64 = 5;
const SHIELD: u8 = 0;
const FLASH_SHIFT: u8 = 3;
/// Units a second.
const SPEED: f64 = 160.0;
const BOOST_SPEED: f64 = 384.0;
const POWERUP_DIAMETER: f64 = 24.0;
/// The world's units to a unit of food's diameter.
const SCALE: f64 = 8.0;
/// What a kill is worth, on top of the size it brings.
const KILL_REWARD: f64 = 0.5;
/// What dying costs, on top of the size lost.
const DEATH_COST: f64 = 1.0;

/// How a life went.
#[derive(Clone, Debug, PartialEq)]
pub struct Life {
    pub number: u64,
    /// Whether the learner played it, or the fixed rule.
    pub learner: bool,
    pub decisions: u64,
    pub peak: usize,
    pub kills: usize,
}

pub struct Player {
    join: Vec<u8>,
    pub learner: Learner,
    you: Option<u16>,
    alive: bool,
    wants_join: bool,
    snapshot: Option<Snapshot>,
    since: u32,
    heading: Option<f64>,
    size: usize,
    life: Life,
    ended: Vec<Life>,
}

fn new_life(number: u64) -> Life {
    Life { number, learner: number % RULE_EVERY != 0, decisions: 0, peak: 16, kills: 0 }
}

/// What snake `me` of the snapshot has round it, going `heading` degrees.
pub fn look(snapshot: &Snapshot, you: u16, heading: f64) -> Option<Seen> {
    let me = snapshot.snakes.iter().find(|s| s.id == you)?;
    let (x, y) = me.head()?;
    let head = (x + me.width / 2.0, y + me.width / 2.0);
    let offset = |x: f64, y: f64| (delta(head.0, x), delta(head.1, y));
    let mut seen = Seen {
        heading,
        size: me.size,
        half_width: me.width / 2.0,
        boosting: me.boosting,
        shielded: me.powers & (1 << SHIELD) != 0 && me.powers & (1 << (FLASH_SHIFT + SHIELD)) == 0,
        ..Seen::default()
    };
    for other in snapshot.snakes.iter().filter(|s| s.id != you) {
        let radius = other.width / 2.0;
        for &(x, y, _) in other.runs.iter().flatten() {
            let (dx, dy) = offset(x + radius, y + radius);
            if dx.hypot(dy) - radius < LOOK {
                seen.bodies.push((dx, dy, radius));
            }
        }
        if let Some((x, y)) = other.head() {
            let (dx, dy) = offset(x + radius, y + radius);
            if dx.hypot(dy) <= LOOK {
                let bigger = other.size >= me.size;
                seen.heads.push((dx, dy, bigger));
                let lead = if other.boosting { BOOST_SPEED } else { SPEED } * LEAD_SECONDS;
                let (sin, cos) = other.heading().to_radians().sin_cos();
                seen.coming.push((dx + cos * lead, dy + sin * lead, bigger));
            }
        }
    }
    for piece in &snapshot.food {
        let (dx, dy) = offset(piece.x + piece.diameter / 2.0, piece.y + piece.diameter / 2.0);
        if dx.hypot(dy) <= LOOK {
            seen.food.push((dx, dy, piece.diameter / SCALE));
            if piece.remains {
                seen.glitter.push((dx, dy));
            }
        }
    }
    for &(x, y, kind) in &snapshot.powerups {
        let (dx, dy) = offset(x + POWERUP_DIAMETER / 2.0, y + POWERUP_DIAMETER / 2.0);
        if kind < 3 && dx.hypot(dy) <= LOOK {
            seen.powerups.push((dx, dy));
        }
    }
    Some(seen)
}

impl Player {
    /// `join` is the message that enters the world (`wire::join` or `wire::join_ai`).
    pub fn new(join: Vec<u8>, learner: Learner) -> Player {
        Player {
            join,
            learner,
            you: None,
            alive: false,
            wants_join: true,
            snapshot: None,
            since: 0,
            heading: None,
            size: 16,
            life: new_life(1),
            ended: Vec::new(),
        }
    }

    /// Start counting lives from `number`, after a restart.
    pub fn resume_at(&mut self, number: u64) {
        self.life = new_life(number.max(1));
    }

    /// The lives finished since this was last asked.
    pub fn take_lives(&mut self) -> Vec<Life> {
        std::mem::take(&mut self.ended)
    }

    pub fn on_message(&mut self, bytes: &[u8]) {
        match wire::decode(bytes) {
            Some(Message::Welcome { you }) => {
                self.you = Some(you);
                self.alive = false;
            }
            Some(Message::Snapshot(snapshot)) => {
                let me = self.you.and_then(|you| snapshot.snakes.iter().find(|s| s.id == you)).filter(|s| s.head().is_some());
                match me.map(|s| (s.size.max(1), s.kills)) {
                    Some((size, kills)) => {
                        if self.alive && self.life.learner {
                            let grown = (size as f64 / self.size as f64).ln();
                            let killed = kills.saturating_sub(self.life.kills) as f64;
                            self.learner.reward(grown + KILL_REWARD * killed);
                        }
                        self.alive = true;
                        self.size = size;
                        self.life.peak = self.life.peak.max(size);
                        self.life.kills = kills;
                    }
                    None => self.lost(),
                }
                self.snapshot = Some(snapshot);
                self.since += 1;
            }
            Some(Message::Died) => self.lost(),
            _ => {}
        }
    }

    fn lost(&mut self) {
        if !self.alive {
            return;
        }
        self.alive = false;
        if self.life.learner {
            self.learner.reward(-(self.size as f64 / 16.0).ln().max(0.0) - DEATH_COST);
            self.learner.died();
        }
        let next = new_life(self.life.number + 1);
        self.ended.push(std::mem::replace(&mut self.life, next));
        self.you = None;
        self.heading = None;
        self.size = 16;
        self.wants_join = true;
    }

    /// What to send now, if anything.
    pub fn step(&mut self) -> Option<Vec<u8>> {
        if std::mem::take(&mut self.wants_join) {
            return Some(self.join.clone());
        }
        if !self.alive || self.since < DECIDE_EVERY {
            return None;
        }
        self.since = 0;
        let you = self.you?;
        let snapshot = self.snapshot.as_ref()?;
        let me = snapshot.snakes.iter().find(|s| s.id == you)?;
        let heading = self.heading.unwrap_or_else(|| me.heading());
        let seen = look(snapshot, you, heading)?;
        let chosen: Move = if self.life.learner { self.learner.act(&features(&seen)) } else { Brain::unbred().choose(&seen) };
        self.life.decisions += 1;
        let angle = chosen.angle(heading);
        self.heading = Some(angle);
        Some(wire::steer(angle, chosen.boost))
    }
}
