#!/bin/bash
# Pull every container algorithm's image to a .sif once, on a login node
# (compute nodes often have no internet). Needed only for --containers.
#     bash hpc/pull_containers.sh            # all 6 images (several GB each)
#     bash hpc/pull_containers.sh MEOMI      # just one
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/config.sh
activate_env
mkdir -p "$MULTIGCN_SIF_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
command -v apptainer >/dev/null || { echo "apptainer not found: module load $APPTAINER_MODULE"; exit 1; }
python - "$@" <<'PY'
import sys
from multigcn.registry import ALGORITHMS, Runtime
from multigcn.inference.runners import ApptainerRunner
want = set(sys.argv[1:])
for n, s in ALGORITHMS.items():
    if s.runtime in (Runtime.DOCKER, Runtime.PYTHON_ISOLATED) and s.docker_image and (not want or n in want):
        r = ApptainerRunner(s)
        r.pull()
        print(f"{n:10} {r.sif()}  workdir={r.workdir() or '/'}")
PY
