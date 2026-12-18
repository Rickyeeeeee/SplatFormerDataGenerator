#!/usr/bin/env bash
set -euo pipefail

python preprocess_gaussiancube.py \
  --image-dataset-root /project/ricky/shapenet-sr-data \
  --gs-dataset-root /project/ricky/shapenet-sr-data-default-4096 \
  --output-root /project/ricky/shapenet-gaussiancube \
  --strategy default --resolutions 128 --grid-size 16 --bound 0.45 --num-workers 1 "$@"
