# SPDX-License-Identifier: MIT-0
"""``python -m studioforge_tenant keys ...``: see :mod:`studioforge_tenant.keys`."""

from __future__ import annotations

import sys

from studioforge_tenant import keys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] != "keys":
        print("usage: python -m studioforge_tenant keys list|set|test|remove --file <secrets file>")
        return 2
    return keys.main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
