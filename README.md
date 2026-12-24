# Worm bot

A bot that joins [Worm](https://worm.webstersystems.co.uk/), a multiplayer snake game, sees only what a player is sent, and
learns how to play from what happens to it. The game itself is not in this repository.

[How it is doing](REPORT.md) · [How it learns](#how-it-learns) · [A tiny AI](#a-tiny-ai) · [History](#history)

## Run your own

You need [Rust](https://rustup.rs/).

    WORM_SERVER=wss://worm.webstersystems.co.uk/ws WORM_BOT_NAME=MyBot cargo run --release

In PowerShell:

    $env:WORM_SERVER = "wss://worm.webstersystems.co.uk/ws"; $env:WORM_BOT_NAME = "MyBot"; cargo run --release

It plays until you stop it. What it has learned is in `data/brain.json`, saved every minute and carried on with next time, and
every life is a line of `data/lives.csv`. `python reports/report.py data/lives.csv REPORT.md` sums them up.

It plays in the live game with everyone else, so please run one, not many.

## How it learns

**What it sees.** About 8 times a second (less when the game is quiet and running slowly) it looks along 16 directions and
measures the same 14 things about each.

| # | Measured for each direction |
|---|---|
| 1 | How far the way is clear |
| 2 | How clear the directions either side are |
| 3 | Food within 100 units |
| 4 | Food between 100 and 300 units |
| 5 | A head at least as big that way, and how close |
| 6 | A smaller head that way, and how close |
| 7 | How far it would have to turn |
| 8 | Its own size |
| 9 | How hemmed in it is |
| 10 | Whether it is boosting |
| 11 | Glitter (a dead snake's food) |
| 12 | Where a bigger head will be in 0.6 s |
| 13 | Where a smaller head will be in 0.6 s |
| 14 | A power-up |

**Its brain.** One small network (14 inputs, 8 middle units, 2 outputs: how good is this way, and whether to boost) is used
for all 16 directions, 138 numbers in all. A hand-written score is added to it (avoid blocked ways, go to food, shy from
bigger heads), so even a blank brain can play.

**Learning** (`src/learn.rs`, an actor-critic):

1. The scores become chances, and it picks a direction by chance, so it sometimes tries things.
2. What follows is its reward: growing is good, a kill is good, dying is bad.
3. A second small network guesses how well things will go from here.
4. Moves that turned out better than guessed are made more likely; worse ones less. A move gets credit for about the next
   six seconds.

**Is it really improving?** Every fifth life is played by the fixed hand-written score alone, in the same world.
[The report](REPORT.md) sets the two side by side.

**Where it stands.** It does not yet get better by playing. In tests in a copy of the game, bots that learned from a blank brain
did about the same as ones that did not, and bots that learned from a good starting brain did worse than ones that left it alone.
Treat the learning as an experiment to improve on. No trained brain is included: a new bot starts from the hand-written score.

**Limits.** It has no memory from one move to the next, sees 300 units, and cannot plan a manoeuvre such as encircling.

## A tiny AI

This is a tiny AI: its whole brain is 138 numbers. The inspiration was Andrej Karpathy's
[microgpt](https://karpathy.github.io/2026/02/12/microgpt/), which shows a complete GPT, training and all, in about 200 lines of
plain Python: proof that an AI can be small enough to read in one sitting. The first Worm bot was built on that idea. This one is
not a GPT and does not use microgpt's code.

## History

| Date | Change |
|---|---|
| 2026-11-04 | microgpt ported to Rust |
| 2026-11-11 | First bot joins the game: a fixed rule, then microgpt judging moves |
| 2026-11-17 | Guards against its weights running away |
| 2026-12-23 | Measured: no better than the rule |
| 2026-12-23 | A new brain that looks 16 ways, first bred offline by evolution |
| 2026-12-23 | This bot: the same brain, learning from every move it makes in the game |

## Licence

MIT: see [LICENSE](LICENSE).
