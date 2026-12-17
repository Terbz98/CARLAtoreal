#!/bin/bash
# Pull the published fp16 weights into pix2pixHD/checkpoints/ so the render scripts find
# them. Takes the release tag as its only argument; defaults to the latest release.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
REPO=${REPO:-Terbz98/CARLAtoreal}
TAG=${1:-latest}
CK=$HERE/pix2pixHD/checkpoints

if [ "$TAG" = latest ]; then
  BASE="https://github.com/$REPO/releases/latest/download"
else
  BASE="https://github.com/$REPO/releases/download/$TAG"
fi

for M in carla2real_semantic_v93n carla2real_semantic_v97nsc carla2real_semantic_v97nI2 carla2real_semantic_v97nID; do   # licensed lineage only (v93n from scratch; v97nsc = v93n -> v97n -> v97nsc; v97nI2 = v97nsc + car critic on the same licensed night corpus; v97nID = v97nI2 + DINOv2 prior, same corpus); see weights/README.md
  mkdir -p "$CK/$M"
  DST=$CK/$M/latest_net_G.pth
  if [ -s "$DST" ]; then
    echo "  $M already present, skipping"
    continue
  fi
  echo "  fetching $M"
  # --no-check-certificate: this project is developed behind an SSL-intercepting corporate proxy.
  # Drop the flag if you are not.
  wget --no-check-certificate -q --show-progress -O "$DST" "$BASE/${M}_G_fp16.pth"
done
echo "weights are in $CK"
