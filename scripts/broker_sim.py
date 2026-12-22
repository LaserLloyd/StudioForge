#!/usr/bin/env python
# SPDX-License-Identifier: MIT-0
"""Run the broker simulator: a named scenario, random traffic, or a trace.

    python scripts/broker_sim.py --scenario night
    python scripts/broker_sim.py --random 7 --days 3 --json
    python scripts/broker_sim.py --trace day.jsonl            # the broker against vt.1
    python scripts/broker_sim.py --from-log server.log --out day.jsonl

``--from-log`` keeps tenant (as t1, t2 ...), cards, times and class, and nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from studioforge.broker import simulator  # noqa: E402


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--trace", type=Path, help="replay a JSON Lines trace")
    what.add_argument("--scenario", choices=sorted(simulator.SCENARIOS))
    what.add_argument("--random", type=int, metavar="SEED", help="random traffic")
    what.add_argument("--from-log", type=Path, metavar="FILE", help="reduce a log to a trace")
    parser.add_argument("--days", type=float, default=3.0, help="with --random (default 3)")
    parser.add_argument("--exact", action="store_true", help="with --trace: the very same cards")
    parser.add_argument("--out", type=Path, help="with --from-log: where the trace goes")
    parser.add_argument("--keep-names", action="store_true", help="with --from-log")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    if args.from_log and not args.out:
        parser.error("--from-log needs --out")
    return args


def _show(columns: dict[str, dict], as_json: bool) -> None:
    print(json.dumps(columns, indent=2) if as_json else simulator.table_of(columns))


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.from_log:
            with args.from_log.open(encoding="utf-8", errors="replace") as lines:
                rows = simulator.reduce_log(lines, keep_names=args.keep_names)
            args.out.write_text(simulator.dump_trace(rows), encoding="utf-8", newline="\n")
            print(f"{len(rows)} rows written to {args.out}")
        elif args.trace:
            with args.trace.open(encoding="utf-8") as lines:
                rows = simulator.read_trace(lines)
            _show(simulator.compare(rows, exact=args.exact), args.json)
        elif args.scenario:
            _show(
                {args.scenario: simulator.SCENARIOS[args.scenario]().metrics.to_dict()}, args.json
            )
        else:
            sim = simulator.random_traffic(args.random, args.days)
            _show({f"seed {args.random}": sim.metrics.to_dict()}, args.json)
            checker = sim.checker
            if checker is not None and not args.json:
                print(f"checked: {checker.counts}")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except AssertionError as error:
        print(f"a rule was broken: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
