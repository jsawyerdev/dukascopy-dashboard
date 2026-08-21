#!/usr/bin/env bash
# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.
#
# One-shot pipeline, all four instruments, default settings:
#   1. fetch/update persisted data, backfilling any gap since the last run
#   2. refit the regime detector
#   3. print a JSON snapshot of both, timestamped relative to now
#
# Each step only does its own job and reads/writes the shared data/ and
# output/ directories -- this script does no work itself beyond sequencing
# them, and is safe to run on a schedule (cron, launchd, a loop) or by hand.
#
# For anything other than the defaults (a subset of instruments, a
# different lookback, a resample rule, ...), call the three commands below
# directly -- their flag sets differ enough that blindly forwarding
# arguments to all three here would silently break on many combinations.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON=.venv/bin/python
if [ ! -x "$PYTHON" ]; then
  echo "no venv at .venv/ -- run: python3.13 -m venv .venv && .venv/bin/pip install -e ." >&2
  exit 1
fi

echo "== 1/3: updating persisted data + overlay plots ==" >&2
"$PYTHON" -m dukascopy_dashboard.cli

echo "== 2/3: fitting regime detector + timeline plots ==" >&2
"$PYTHON" -m dukascopy_dashboard.regime.cli

echo "== 3/3: JSON snapshot ==" >&2
"$PYTHON" -m dukascopy_dashboard.summary --write output/summary.json
