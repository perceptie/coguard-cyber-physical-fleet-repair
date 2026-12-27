#!/usr/bin/env bash
# Run in a disposable copy of the published repository.
set -euo pipefail
CHECKS=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}
test -f code/coguard_v2/build.sh && test -f verify_artifact.py && test -f SHA256SUMS || {
    echo 'Run this script from the root of a disposable copy of the replication release.' >&2
    exit 2
}
if test "$CHECKS" = "$PWD"; then
    echo 'Keep the reanalysis in a separate directory from the replication release.' >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
export COGUARD_OUTPUT="$out"
"$PYTHON" -B - "$CHECKS" <<'PY'
from pathlib import Path
from hashlib import sha256
import sys
if not __debug__:
    sys.exit("Python assertions must be enabled")
base=Path(sys.argv[1])
for line in (base/"SHA256SUMS").read_text().splitlines():
    digest, filename=line.split("  ",1)
    assert sha256((base/filename).read_bytes()).hexdigest()==digest, filename
print("Companion files verified")
PY
"$PYTHON" -B verify_artifact.py
"$PYTHON" -B "$CHECKS/verify_extra.py" --rerank
bash code/coguard_v2/build.sh
"$PYTHON" -B "$CHECKS/numerical_checks.py" > "$out/numerical.json"
"$PYTHON" -B "$CHECKS/check_boundaries.py" small > "$out/small.log"
"$PYTHON" -B "$CHECKS/check_boundaries.py" starts > "$out/starts.log"
"$PYTHON" -B "$CHECKS/check_boundaries.py" adaptive "$out/adaptive.jsonl" > "$out/adaptive.log"
"$PYTHON" -B "$CHECKS/replay_controls.py" "$out/paired.csv" > "$out/controls.json"
"$PYTHON" -B "$CHECKS/publication_effects.py" "$out/branches.csv" > "$out/effects.json"
"$PYTHON" -B "$CHECKS/calendar_replay.py" "$out/calendar.csv" > "$out/calendar.json"
"$PYTHON" -B "$CHECKS/clock_checks.py" > "$out/clocks.json"
"$PYTHON" -B "$CHECKS/rejected.py" > "$out/rejected.json"
"$PYTHON" -B "$CHECKS/ordering.py" > "$out/ordering.json"
"$PYTHON" -B "$CHECKS/scope_checks.py" > "$out/scope.json"
"$PYTHON" -B "$CHECKS/event_cuts.py" > "$out/event-cuts.log"
"$PYTHON" -B "$CHECKS/exact_rates.py" "$out/rates.csv" > "$out/rates.json"
for name in adaptive.jsonl paired.csv controls.json rates.csv rates.json adaptive.log starts.log small.log numerical.json branches.csv effects.json clocks.json calendar.csv calendar.json rejected.json ordering.json scope.json event-cuts.log
do
    cmp "$out/$name" "$CHECKS/$name"
    echo "Clean reconstruction: $name identical."
done
echo 'Replication release and supplementary reanalysis passed.'
