//! `worm-bot`: join a game of Worm, play, and learn from it until stopped.
//!
//! `WORM_SERVER` (default `ws://127.0.0.1:8090`), `WORM_BOT_NAME` (default `Learner`), `WORM_BOT_DATA` (default `data`) for
//! what it learns (`brain.json`) and how each life went (`lives.csv`), and `WORM_AI_KEY` for a server's owner, so the bot does
//! not count as someone playing.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tungstenite::Message;
use worm_bot::brain::Brain;
use worm_bot::learn::Learner;
use worm_bot::player::{Life, Player};
use worm_bot::wire;

const SAVE_EVERY: Duration = Duration::from_secs(60);

fn setting(name: &str, otherwise: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| otherwise.to_owned())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn record(path: &Path, life: &Life, updates: u64) -> std::io::Result<()> {
    let new = !path.exists();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if new {
        writeln!(file, "time,life,who,decisions,peak,kills,updates")?;
    }
    let who = if life.learner { "learner" } else { "rule" };
    writeln!(file, "{},{},{who},{},{},{},{updates}", now(), life.number, life.decisions, life.peak, life.kills)
}

/// The number of the life after the last one written down.
fn next_life(path: &Path) -> u64 {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines().last().and_then(|line| line.split(',').nth(1)).and_then(|n| n.parse::<u64>().ok()).map_or(1, |n| n + 1)
}

fn save(path: &Path, learner: &Learner) {
    let temporary = path.with_extension("tmp");
    if let Err(problem) = std::fs::write(&temporary, learner.save()).and_then(|_| std::fs::rename(&temporary, path)) {
        eprintln!("could not save {}: {problem}", path.display());
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = setting("WORM_SERVER", "ws://127.0.0.1:8090");
    let name = setting("WORM_BOT_NAME", "Learner");
    let data = PathBuf::from(setting("WORM_BOT_DATA", "data"));
    std::fs::create_dir_all(&data)?;
    let (brain_file, lives_file) = (data.join("brain.json"), data.join("lives.csv"));
    let learner = match std::fs::read_to_string(&brain_file) {
        Ok(json) => Learner::load(&json, now())?,
        Err(_) => Learner::new(Brain::unbred(), now()),
    };
    println!("{name} joining {url}; {} updates learned so far", learner.updates());
    let join = match std::env::var("WORM_AI_KEY") {
        Ok(key) => wire::join_ai(&name, &key),
        Err(_) => wire::join(&name),
    };
    let mut player = Player::new(join, learner);
    player.resume_at(next_life(&lives_file));

    let (mut socket, _) = tungstenite::connect(&url)?;
    let mut saved = Instant::now();
    loop {
        while let Some(message) = player.step() {
            socket.send(Message::Binary(message))?;
        }
        match socket.read() {
            Ok(Message::Binary(bytes)) => player.on_message(&bytes),
            Ok(Message::Close(_)) => break,
            Ok(_) => {}
            Err(problem) => {
                eprintln!("connection lost: {problem}");
                break;
            }
        }
        for life in player.take_lives() {
            let who = if life.learner { "learner" } else { "rule" };
            println!("life {} ({who}): peak {}, kills {}, {} moves", life.number, life.peak, life.kills, life.decisions);
            if let Err(problem) = record(&lives_file, &life, player.learner.updates()) {
                eprintln!("could not record the life: {problem}");
            }
        }
        if saved.elapsed() >= SAVE_EVERY {
            save(&brain_file, &player.learner);
            saved = Instant::now();
        }
    }
    save(&brain_file, &player.learner);
    std::process::exit(1);
}
