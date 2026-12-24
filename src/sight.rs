//! What a snake has round it, measured along each of `DIRECTIONS` headings.

pub const DIRECTIONS: usize = 16;
/// How far it looks.
pub const LOOK: f64 = 300.0;
/// Food nearer than this counts as near.
pub const NEAR_FOOD: f64 = 100.0;
/// Clear to here; clear of its neighbours; food near; food far; bigger head; smaller head; how far round; own size; how
/// hemmed in; boosting; glitter (a dead snake's food); where a bigger head is going; where a smaller one is going; a power-up.
pub const FEATURES: usize = 14;
/// How far ahead in time a head is followed to where it is going.
pub const LEAD_SECONDS: f64 = 0.6;

/// What each direction measures; direction 0 is straight ahead, going clockwise.
pub type Ring = [[f64; FEATURES]; DIRECTIONS];

/// What is round one head, in world units from it.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    /// Degrees, the way it is going.
    pub heading: f64,
    pub size: usize,
    pub half_width: f64,
    pub boosting: bool,
    /// Circles of other snakes' bodies: middle and radius.
    pub bodies: Vec<(f64, f64, f64)>,
    /// Food: middle and diameter.
    pub food: Vec<(f64, f64, f64)>,
    /// Other heads: middle, and whether that snake is bigger.
    pub heads: Vec<(f64, f64, bool)>,
    /// Where those heads will be shortly if they carry straight on, and whether bigger.
    pub coming: Vec<(f64, f64, bool)>,
    /// The middles of the food that is a dead snake's (also in `food`).
    pub glitter: Vec<(f64, f64)>,
    /// The middles of the power-ups lying in view.
    pub powerups: Vec<(f64, f64)>,
    /// Carrying a shield that is not about to run out: it passes through other snakes.
    pub shielded: bool,
}

/// The measures of every direction.
pub fn features(seen: &Seen) -> Ring {
    let mut rows: Ring = [[0.0; FEATURES]; DIRECTIONS];
    let step = 360.0 / DIRECTIONS as f64;
    let ways: Vec<(f64, f64)> = (0..DIRECTIONS)
        .map(|d| {
            let angle = (seen.heading + d as f64 * step).to_radians();
            (angle.cos(), angle.sin())
        })
        .collect();

    let mut clear = [LOOK; DIRECTIONS];
    let walls: &[(f64, f64, f64)] = if seen.shielded { &[] } else { &seen.bodies };
    for &(x, y, radius) in walls {
        let reach = radius + seen.half_width;
        for (d, &(wx, wy)) in ways.iter().enumerate() {
            let along = x * wx + y * wy;
            let across = x * wy - y * wx;
            if along > 0.0 && across.abs() < reach {
                let hit = (along - (reach * reach - across * across).sqrt()).max(0.0);
                clear[d] = clear[d].min(hit);
            }
        }
    }

    let mut near = [0.0; DIRECTIONS];
    let mut far = [0.0; DIRECTIONS];
    for &(x, y, diameter) in &seen.food {
        let distance = x.hypot(y);
        if distance > LOOK {
            continue;
        }
        let bearing = (y.atan2(x).to_degrees() - seen.heading).rem_euclid(360.0);
        let d = (bearing / step).round() as usize % DIRECTIONS;
        let worth = diameter * diameter;
        // Its own direction in full, the ones beside it by half, so a heading between two is not blind.
        for (at, share) in [(d, 1.0), ((d + 1) % DIRECTIONS, 0.5), ((d + DIRECTIONS - 1) % DIRECTIONS, 0.5)] {
            if distance <= NEAR_FOOD {
                near[at] += worth * share;
            } else {
                far[at] += worth * share;
            }
        }
    }

    let mut glitter = [0.0; DIRECTIONS];
    for &(x, y) in &seen.glitter {
        let closeness = 1.0 - x.hypot(y) / LOOK;
        if closeness <= 0.0 {
            continue;
        }
        let bearing = (y.atan2(x).to_degrees() - seen.heading).rem_euclid(360.0);
        let d = (bearing / step).round() as usize % DIRECTIONS;
        for (at, share) in [(d, 1.0), ((d + 1) % DIRECTIONS, 0.5), ((d + DIRECTIONS - 1) % DIRECTIONS, 0.5)] {
            glitter[at] += closeness * share;
        }
    }

    let mut power = [0.0f64; DIRECTIONS];
    for &(x, y) in &seen.powerups {
        let closeness = 1.0 - x.hypot(y) / LOOK;
        let bearing = (y.atan2(x).to_degrees() - seen.heading).rem_euclid(360.0);
        let d = (bearing / step).round() as usize % DIRECTIONS;
        for (at, share) in [(d, 1.0), ((d + 1) % DIRECTIONS, 0.5), ((d + DIRECTIONS - 1) % DIRECTIONS, 0.5)] {
            power[at] = power[at].max(closeness * share);
        }
    }

    // How near each way something is: the strongest of the bigger ones and of the smaller ones.
    let towards_each = |places: &[(f64, f64, bool)]| {
        let mut bigger = [0.0f64; DIRECTIONS];
        let mut smaller = [0.0f64; DIRECTIONS];
        for &(x, y, is_bigger) in places {
            let distance = x.hypot(y).max(1.0);
            for (d, &(wx, wy)) in ways.iter().enumerate() {
                let towards = ((x * wx + y * wy) / distance).max(0.0);
                let closeness = (1.0 - distance / LOOK).max(0.0) * towards * towards;
                let slot = if is_bigger { &mut bigger[d] } else { &mut smaller[d] };
                *slot = slot.max(closeness);
            }
        }
        (bigger, smaller)
    };
    let (bigger, smaller) = towards_each(&seen.heads);
    let (bigger_going, smaller_going) = towards_each(&seen.coming);

    let hemmed = 1.0 - clear.iter().sum::<f64>() / (DIRECTIONS as f64 * LOOK);
    let size = (seen.size.max(16) as f64 / 16.0).ln() / 6.0;
    for d in 0..DIRECTIONS {
        let beside = clear[(d + 1) % DIRECTIONS].min(clear[(d + DIRECTIONS - 1) % DIRECTIONS]);
        rows[d] = [
            clear[d] / LOOK,
            beside / LOOK,
            (near[d] / 8.0).tanh(),
            (far[d] / 20.0).tanh(),
            bigger[d],
            smaller[d],
            d.min(DIRECTIONS - d) as f64 / (DIRECTIONS / 2) as f64,
            size,
            hemmed,
            seen.boosting as u8 as f64,
            (glitter[d] / 4.0).tanh(),
            bigger_going[d],
            smaller_going[d],
            power[d],
        ];
    }
    rows
}
