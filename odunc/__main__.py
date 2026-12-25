"""python -m odunc readings.csv: limits for each disk type in the table and the disks with an alarm.
The table has one row for each disk and day: date, serial_number, model, failure (1 on the day of a failure, if you know it), smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw, smart_199_raw."""
import argparse
import sys

from .core import Alarm, Readings, rank, replay
from .made_up import fleet


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m odunc", description=__doc__)
    a.add_argument("table", help="CSV file with the readings")
    a.add_argument("--target", type=float, default=0.01, help="share of healthy disks that may get a false alarm in two weeks (default 0.01)")
    a.add_argument("--model", choices=("borrowed", "equal"), default="borrowed", help="points learned from other disk types, or equal weights")
    a.add_argument("--on", help="day for which the alarms are given, such as 2026-05-01 (default: the last one)")
    a.add_argument("--top", type=int, default=20, help="show at most so many disks (default 20)")
    a.add_argument("--all", action="store_true", help="show the disks in order, also those without an alarm")
    a.add_argument("--replay", action="store_true", help="tell what the alarm would have done with this history (needs the column failure)")
    a.add_argument("--example", action="store_true", help="write an invented table under this name first")
    a = a.parse_args(argv)
    try:
        if a.example:
            fleet(1500, days=130, worn=0.1, fails=0.03, start="2026-01-01", seed=1).to_csv(a.table)
        r = Readings.from_csv(a.table)
        alarm = Alarm(r, a.target, a.model, a.on)
        print(alarm)
        found = rank(r, a.model, a.on) if a.all else alarm.check(on=a.on)
        print(f"{len(found)} disks" + ("" if a.all else " with an alarm") + f" in the two weeks up to {r.date(alarm.on)}" + (f", the first {a.top}:" if len(found) > a.top else ":" if found else ""))
        for c in found[:a.top]:
            print("  " + (c.kind + "  " if len(alarm.limits) > 1 else "") + str(c))
        if a.replay:
            for k, x in replay(r, a.target, a.model).items():
                print(f"{k}, this history again: {x['found']} of {x['failures']} failures called before they came, {x['false alarms']} false alarms in {x['healthy windows']:,} healthy windows of two weeks")
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
