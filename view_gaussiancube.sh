#!/usr/bin/env bash
set -euo pipefail

root=/project/ricky/shapenet-gaussiancube/shapenet/128
CUDA_VISIBLE_DEVICE=1 python view_gaussiancube.py \
  --volume "$root/volume_act/03001627/1006be65e7bc937e9141f9b58470d646.pt" \
  --mean "$root/mean_volume_act.pt" --std "$root/std_volume_act.pt" \
  --bound 0.5 --port 8080 "$@"
