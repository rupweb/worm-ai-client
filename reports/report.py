"""Turns the bot's lives.csv into REPORT.md: each week, the learner beside the fixed rule.

    python report.py <lives.csv> <REPORT.md to write>
"""
import csv
import datetime
import io
import os
import statistics
import sys


def week_of(seconds):
    """The Monday of the week, as a date."""
    day = datetime.datetime.fromtimestamp(int(seconds), datetime.timezone.utc).date()
    return (day - datetime.timedelta(days=day.weekday())).isoformat()


def build(lives_text):
    lives = list(csv.DictReader(io.StringIO(lives_text)))
    lines = ["# How the bot is doing", ""]
    if not lives:
        return "\n".join(lines + ["No lives recorded yet.", ""])
    lines += [
        f"{len(lives)} lives and {lives[-1]['updates']} updates so far. Every fifth life is played by the fixed hand-written "
        "rule, in the same world, so there is something to compare with. Each cell is learner / rule.",
        "",
        "| Week from | Lives | Typical moves survived | Typical peak size | Kills a life |",
        "|---|---|---|---|---|",
    ]
    weeks = {}
    for life in lives:
        weeks.setdefault(week_of(life["time"]), {}).setdefault(life["who"], []).append(life)

    def cells(week, show):
        return " / ".join(show(week[who]) if who in week else "-" for who in ["learner", "rule"])

    def count(week):
        return " / ".join(str(len(week.get(who, []))) for who in ["learner", "rule"])

    def typical(key):
        return lambda rows: f"{statistics.median(int(r[key]) for r in rows):.0f}"

    def kills(rows):
        return f"{sum(int(r['kills']) for r in rows) / len(rows):.2f}"

    for name in sorted(weeks, reverse=True):
        week = weeks[name]
        lines.append(f"| {name} | {count(week)} | {cells(week, typical('decisions'))} | {cells(week, typical('peak'))} | {cells(week, kills)} |")
    return "\n".join(lines + [""])


if __name__ == "__main__":
    source, out = sys.argv[1], sys.argv[2]
    text = open(source, encoding="utf-8").read() if os.path.exists(source) else ""
    open(out, "w", encoding="utf-8").write(build(text))
