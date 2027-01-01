# SPDX-License-Identifier: MIT-0
"""``python -m studioforge_tenant.testing``: the fake broker on loopback until Ctrl+C."""

from __future__ import annotations

import argparse
import time

from studioforge_tenant.testing.fake_broker import MODES, PROTOCOLS, FakeBroker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m studioforge_tenant.testing",
        description="A fake StudioForge broker on 127.0.0.1. No key is needed; nothing is saved.",
    )
    parser.add_argument("--port", type=int, default=0, help="0 (default) picks a free port")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="vt.2")
    parser.add_argument("--mode", choices=MODES, default="enforce")
    parser.add_argument("--speed", type=float, default=1.0, help="divides server-side durations")
    parser.add_argument(
        "--plan-ahead", action="store_true", help="the server's leases.plan_ahead: send move_to"
    )
    args = parser.parse_args(argv)
    if not args.speed > 0:
        parser.error("--speed must be above 0")
    try:
        fake = FakeBroker(
            port=args.port,
            protocol=args.protocol,
            speed=args.speed,
            mode=args.mode,
            plan_ahead=args.plan_ahead,
        ).start()
    except (OSError, OverflowError) as exc:
        parser.exit(1, f"cannot listen on 127.0.0.1:{args.port}: {exc}\n")
    print(f"fake {args.protocol} broker on {fake.url} (Ctrl+C stops it)", flush=True)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        fake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
