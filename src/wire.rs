//! The messages between the game and a player, as much of them as a bot needs.
pub const WORLD: f64 = 32_768.0;
const POSITION_STEPS: f64 = 4.0;
const ANGLE_STEPS: f64 = 100.0;
/// The skin byte that says eight bytes of design follow.
const DESIGNED_SKIN: u8 = 250;

#[derive(Clone, Debug, PartialEq)]
pub struct Snake {
    pub id: u16,
    pub width: f64,
    pub boosting: bool,
    pub size: usize,
    pub kills: usize,
    /// One bit for each power-up held, and three bits higher one for each about to run out.
    pub powers: u8,
    /// Stretches of its body in view: each circle's top-left corner, and how far back from the head.
    pub runs: Vec<Vec<(f64, f64, f32)>>,
}

impl Snake {
    /// The top-left corner of its head, if in view.
    pub fn head(&self) -> Option<(f64, f64)> {
        self.runs.first()?.first().filter(|c| c.2 == 0.0).map(|c| (c.0, c.1))
    }

    /// Degrees, from the circle behind the head to the head.
    pub fn heading(&self) -> f64 {
        let (Some(head), Some(behind)) = (self.head(), self.runs.first().and_then(|run| run.get(1))) else { return 0.0 };
        delta(behind.1, head.1).atan2(delta(behind.0, head.0)).to_degrees()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Food {
    pub x: f64,
    pub y: f64,
    pub diameter: f64,
    /// What a dead snake left.
    pub remains: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub snakes: Vec<Snake>,
    pub food: Vec<Food>,
    /// Power-ups lying about: top-left corner and kind.
    pub powerups: Vec<(f64, f64, u8)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Welcome { you: u16 },
    Snapshot(Snapshot),
    Died,
    /// Anything a bot has no use for.
    Other,
}

/// The shortest way from `from` to `to` round the world.
pub fn delta(from: f64, to: f64) -> f64 {
    (to - from + WORLD / 2.0).rem_euclid(WORLD) - WORLD / 2.0
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (taken, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*taken)
    }
    fn skip(&mut self, n: usize) -> Option<()> {
        self.0 = self.0.get(n..)?;
        Some(())
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take::<1>()?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take()?))
    }
    fn i16(&mut self) -> Option<i16> {
        Some(i16::from_le_bytes(self.take()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take()?))
    }
}

/// `None` for a message cut short.
pub fn decode(bytes: &[u8]) -> Option<Message> {
    let mut r = Reader(bytes);
    Some(match r.u8()? {
        101 => Message::Welcome { you: r.u16()? },
        102 => {
            r.skip(8)?; // tick and the server's clock
            let origin = (r.u16()? as f64, r.u16()? as f64);
            let mut snakes = Vec::new();
            for _ in 0..r.u32()? {
                let id = r.u16()?;
                let name = r.u8()? as usize;
                r.skip(name)?;
                let width = r.u16()? as f64;
                let boosting = r.u8()? != 0;
                if r.u8()? == DESIGNED_SKIN {
                    r.skip(8)?;
                }
                r.skip(4 + 8)?; // length and moves
                let size = r.u32()? as usize;
                let kills = r.u32()? as usize;
                let powers = r.u8()?;
                let mut runs = Vec::new();
                for _ in 0..r.u16()? {
                    let mut run = Vec::new();
                    for _ in 0..r.u32()? {
                        let x = (origin.0 + r.i16()? as f64 / POSITION_STEPS).rem_euclid(WORLD);
                        let y = (origin.1 + r.i16()? as f64 / POSITION_STEPS).rem_euclid(WORLD);
                        run.push((x, y, f32::from_le_bytes(r.take()?)));
                    }
                    runs.push(run);
                }
                snakes.push(Snake { id, width, boosting, size, kills, powers, runs });
            }
            let mut food = Vec::new();
            for _ in 0..r.u32()? {
                food.push(Food { x: r.u16()? as f64, y: r.u16()? as f64, diameter: r.u8()? as f64, remains: r.u8()? != 0 });
            }
            let mut powerups = Vec::new();
            for _ in 0..r.u32()? {
                powerups.push((r.u16()? as f64, r.u16()? as f64, r.u8()?));
            }
            Message::Snapshot(Snapshot { snakes, food, powerups })
        }
        104 => Message::Died,
        _ => Message::Other,
    })
}

fn text(out: &mut Vec<u8>, text: &str) {
    let bytes = &text.as_bytes()[..text.len().min(255)];
    out.push(bytes.len() as u8);
    out.extend_from_slice(bytes);
}

pub fn join(name: &str) -> Vec<u8> {
    let mut out = vec![1];
    text(&mut out, name);
    out
}

/// As the server owner's own bot, which does not count as someone playing.
pub fn join_ai(name: &str, key: &str) -> Vec<u8> {
    let mut out = vec![6];
    text(&mut out, name);
    text(&mut out, key);
    out
}

pub fn steer(angle_degrees: f64, boost: bool) -> Vec<u8> {
    let wrapped = (angle_degrees + 180.0).rem_euclid(360.0) - 180.0;
    let mut out = vec![2];
    out.extend_from_slice(&((wrapped * ANGLE_STEPS).round() as i16).to_le_bytes());
    out.push(boost as u8);
    out
}
