#!/bin/bash
# CARLA 1.0 daylight baseline "version 3 + vehicle pass" (2026-12-03): the post-processing chain applied to a v98i2 render.
# On CARLA 1.0 most of the older daylight chain cost Vision Pilot recall, so this keeps only:
#   road shadows (HALOFIX) -> degrain -> steadier (static, 0.85) -> steadier incl. road (0.6) -> vehicle pass (each car keeps
#   its CARLA paint/livery/shading; without it a yellow taxi came out grey) -> keep CARLA lane lines + sidewalk
# usage: sunny_v3_recipe.sh <render.mp4> <recorded_dir> <label_dir> <raw_carla_1920.mp4> <out.mp4>
#   recorded_dir = CARLA recording (rgb/, semantic/); label_dir = Mapillary-65 labels; raw clip at the render's size.
set -eu
R=$1; REC=$2; L=$3; RAW=$4; OUT=$5
P=$(cd "$(dirname "$0")/../.." && pwd)/carla2real/postprocessing
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export FOURCC=${FOURCC:-FFV1}
HALOFIX=1 python3 $P/deepen_road_shadows.py "$R" "$REC/rgb" "$L" $T/1.mkv 2.5 0.9
DIAM=5 SIG=20 python3 $P/degrain.py $T/1.mkv $T/2.mkv
ALPHA=0.85 python3 $P/static_stabilize.py $T/2.mkv "$REC/rgb" "$L" $T/3.mkv
CLS=17,6,3,4,16,30,29,45,15,13,24 ALPHA=0.6 python3 $P/static_stabilize.py $T/3.mkv "$REC/rgb" "$L" $T/4.mkv
python3 $P/vehicle_pass.py $T/4.mkv "$REC/rgb" "$L" $T/5.avi
TAGS=24,2 python3 $P/keep_carla.py $T/5.avi "$RAW" "$REC" "$OUT"
