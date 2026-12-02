#!/bin/bash
# For a cluster with no internet for Docker/Apptainer: run THIS on a machine
# with Docker (your laptop), copy the .tar files into $MULTIGCN_SIF_DIR on the
# cluster, then run `bash hpc/pull_containers.sh` there - it builds each .sif
# from its .tar offline.
#     bash hpc/save_docker_images.sh            # all 8 (large: MATLAB runtime)
#     bash hpc/save_docker_images.sh MEOMI JUMP3
#     scp docker_images/*.tar you@cluster:/share/<group>/<you>/multigcn_sif/
set -eo pipefail
declare -A IMG=(
  [MEOMI]=adriansegura99/geneci_infer-network_meomi:4.0.0
  [NARROMI]=adriansegura99/geneci_infer-network_narromi:4.0.0
  [CMI2NI]=adriansegura99/geneci_infer-network_cmi2ni:4.0.0
  [PCACMI]=adriansegura99/geneci_infer-network_pcacmi:4.0.0
  [LOCPCACMI]=adriansegura99/geneci_infer-network_locpcacmi:4.0.0
  [RSNET]=adriansegura99/geneci_infer-network_rsnet:4.0.0
  [JUMP3]=adriansegura99/geneci_infer-network_jump3:4.0.0
  [GRNVBEM]=adriansegura99/geneci_infer-network_grnvbem:4.0.0
)
mkdir -p docker_images
for n in ${@:-${!IMG[@]}}; do
  i=${IMG[$n]}; [ -n "$i" ] || { echo "unknown: $n"; continue; }
  out="docker_images/$(echo "$i" | tr '/:' '__').tar"     # name the cluster expects
  [ -s "$out" ] && { echo "$n: $out exists"; continue; }
  docker pull --platform linux/amd64 "$i"
  docker save -o "$out" "$i"
  echo "$n -> $out ($(du -h "$out" | cut -f1))"
done
