"""Weekly picks.

    python run_weekly.py              # next week's games that haven't kicked off
    python run_weekly.py --week 15    # a specific week of the current season
    python run_weekly.py --grade      # after games finish: grade logged picks and measure closing-line value
"""
import argparse

from nflmodel import grade, weekly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--sims", type=int, default=10_000)
    a = ap.parse_args()
    if a.grade:
        grade.run()
    else:
        path = weekly.run(week=a.week, n_sims=a.sims)
        print(f"Report: {path}")


if __name__ == "__main__":
    main()
