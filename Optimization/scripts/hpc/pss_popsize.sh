#!/bin/bash
# Shared helper: CMA-ES default offspring size lambda = 4 + floor(3 * ln(K)).
# Usage: pss_popsize.sh <K_or_set_label> [parameter_sets.json]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARG="${1:?K or PSS set label (A/B/C) required}"
SETS_JSON="${2:-${SCRIPT_DIR}/pss_results/parameter_sets.json}"

if [[ "$ARG" =~ ^[ABC]$ ]] && [ -f "$SETS_JSON" ]; then
    python3 - <<PY
import json
from pathlib import Path
import math

payload = json.loads(Path("${SETS_JSON}").read_text())
meta = payload["sets"]["${ARG}"]
k = int(meta["K"])
lam = meta.get("cma_es_popsize")
if lam is None:
    lam = int(4 + math.floor(3 * math.log(max(1, k))))
print(int(lam))
PY
else
    python3 - <<PY
import math
k = max(1, int("${ARG}"))
print(int(4 + math.floor(3 * math.log(k))))
PY
fi
