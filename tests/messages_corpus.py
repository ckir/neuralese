"""A small synthetic colours corpus for the stage 2 tests, in the pinned corpus's CSV layout."""

import csv
import random
from itertools import count
from pathlib import Path

from neuralese.messages.corpus import half_of
from neuralese.messages.settings import Settings
from neuralese.scoring.splits import split_of

COLUMNS = (
    "gameid,clkTime,roundNum,condition,clickStatus,clickColH,clickColS,clickColL,clickLocS,clickLocL,"
    "alt1Status,alt1ColH,alt1ColS,alt1ColL,alt1LocS,alt1LocL,alt2Status,alt2ColH,alt2ColS,alt2ColL,"
    "alt2LocS,alt2LocL,targetD1Diff,targetD2Diff,D1D2Diff,outcome,msgTime,role,contents,workerid_uniq,"
    "numOutcome,numRawWords,numRawChars,numCleanChars,numCleanWords,source"
).split(",")

# The word the speaker uses for the colour of each hue bucket (hue 60 * bucket + 30).
WORDS = ("red", "yellow", "green", "cyan", "blue", "pink")
CONDITIONS = ("far", "split", "close")


def tiny_settings() -> Settings:
    """Small networks and short training for tests that train on the synthetic corpus."""
    return Settings(
        listener_embed=8,
        listener_hidden=16,
        listener_epochs=20,
        listener_batch=16,
        listener_lr=0.01,
        listener_min_count=1,
        agent_hidden=16,
        message_width=4,
        message_norm=2.0,
        channel_noise=0.2,
        agent_epochs=20,
        agent_batch=16,
        agent_lr=0.01,
        translate_contexts=3,
        transfer_contexts=3,
        inventory_grid=(1, 2),
        k_grid=(1, 3),
        compute_threads=1,
    )


def _games(games_per_part: int) -> list[str]:
    """The first `games_per_part` game ids in each of train half A, train half B, development, test."""
    wanted = {("train", "A"): [], ("train", "B"): [], ("development", None): [], ("test", None): []}
    for number in count():
        game = f"g{number}"
        split = split_of(game)
        part = (split, half_of(game) if split == "train" else None)
        if len(wanted[part]) < games_per_part:
            wanted[part].append(game)
        if all(len(games) == games_per_part for games in wanted.values()):
            break
    return [game for games in wanted.values() for game in games]


def _row(game: str, number: int, condition: str, colours: list, outcome: str, time: float, role: str, contents: str):
    """One CSV row. `colours` is [(status, (h, s, l))] for the click, alt1 and alt2 columns."""
    row = {name: "0" for name in COLUMNS}
    row.update(gameid=game, roundNum=str(number), condition=condition, outcome=outcome, role=role)
    row.update(msgTime=repr(float(time)), contents=contents, workerid_uniq="201", source="human")
    for prefix, (status, (hue, saturation, lightness)) in zip(("click", "alt1", "alt2"), colours, strict=True):
        row[f"{prefix}Status"] = status
        row[f"{prefix}ColH"], row[f"{prefix}ColS"], row[f"{prefix}ColL"] = str(hue), str(saturation), str(lightness)
    return [row[name] for name in COLUMNS]


def write_corpus(path: Path, *, games_per_part: int = 3, rounds_per_game: int = 30, seed: int = 0) -> Path:
    """Write the synthetic corpus to `path` and return it."""
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for game in _games(games_per_part):
            for number in range(1, rounds_per_game + 1):
                b0, b1, b2 = rng.sample(range(6), 3)
                target, distr1, distr2 = (((60 * b + 30), 80, 50) for b in (b0, b1, b2))
                if number % 10 == 5:  # the human pair got it wrong: the click is distractor 1
                    colours, outcome = [("distr1", distr1), ("target", target), ("distr2", distr2)], "false"
                else:
                    colours, outcome = [("target", target), ("distr1", distr1), ("distr2", distr2)], "true"
                condition = CONDITIONS[number % 3]
                time = 1_459_877_000_000 + 1000 * number
                if number % 10 == 0:  # no speaker line at all
                    lines = [("listener", "ok")]
                elif number % 7 == 0:
                    lines = [("speaker", WORDS[b0]), ("speaker", "too")]
                else:
                    lines = [("speaker", WORDS[b0])]
                for index, (role, contents) in enumerate(lines):
                    writer.writerow(_row(game, number, condition, colours, outcome, time + index, role, contents))
    return path
