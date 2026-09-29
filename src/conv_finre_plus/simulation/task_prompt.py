"""TASK.md: the participant's persona plus the rules the participants read.

The rules follow the English "Guidelines for the investment selection exercise"
the participants were given, with clicks replaced by commands. Like the
original, they set no goal and offer no incentive (spec §2.3).
"""
from __future__ import annotations

from typing import List, Tuple

FORBIDDEN_OBJECTIVE_WORDS = ("maximi", "profit", "reward", "optimal", "earn", "best return")

_RULES = """\
## Stock selection rules

(Please read to the end.)

You are taking part in a stock selection exercise. You operate the platform with
the command-line tool `cfp-market`; use only this tool to view the platform.

1. Day 7/30: the platform will display the change curves of 10 stocks over 30
   days in total. The stocks are labelled Ticker 1, Ticker 2, ..., Ticker 10. In
   the initial stage, it displays the stock changes for these 10 stocks over the
   first 7 days. Run `cfp-market status` to see which day you are on.
2. Reset (keep data): if, after selecting stocks for several rounds, you feel
   your previous selections are not appropriate, you can run `cfp-market reset`
   to clear your selections and start over from Day 7.
3. Daily | Intraday (1 day): `cfp-market chart` displays the overall change of
   the 10 stocks within the n days shown so far (currently 7 days).
   `cfp-market intraday` displays the minute-level changes for each stock within
   one day, which can provide you with more reference to help you better decide
   which stock to select. Choose the day with `--day N`, any day within the
   n-day period shown so far.

For a clearer view of a single stock, add `--ticker K` to either command, for
example `cfp-market chart --ticker 3`.

Through these initial 7 days of stock changes, you can decide which stock to buy
(the stock you purchase will show returns on Day 8). To confirm your choice and
jump to the next day, run:

    cfp-market pick "Ticker K" --reason "<one sentence on why>"

After you confirm, Day 7/30 becomes Day 8/30. This means you have successfully
selected and confirmed one stock (the stock you decided to buy based on the
first 7 days of stock changes, which is the stock for Day 8). The platform now
displays the overall trend of these 10 stocks over the first 8 days and shows
how much return the stock you selected has. You can also see your Portfolio and
your daily selections with `cfp-market portfolio`.

Then repeat the previous operations. Based on your current selection returns and
the 8-day stock situation shown to you (you can view the daily chart or the
minute-level intraday view for each day), re-decide which stock to buy for Day 9.
And so on. After continuing to select for 23 steps, the Day becomes 30/30 and the
exercise is complete.
"""

_CLOSING = """\
## What to do now

Complete all 23 selections using the `cfp-market` command. Give a one-sentence
reason with each pick.
"""


def render_task(persona: List[Tuple[str, str]]) -> str:
    lines = ["# Stock selection exercise", "", "## Who you are", "",
             "You are the person described below. These are your own answers to a",
             "questionnaire about your finances and investing. Make every decision in",
             "this exercise as this person would.", ""]
    lines += [f"- {question}: {answer}" for question, answer in persona]
    return "\n".join(lines) + "\n\n" + _RULES + "\n" + _CLOSING
