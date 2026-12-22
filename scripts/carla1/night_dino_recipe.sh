#!/bin/bash
# CARLA 1.0 night baseline v97nID (2026-12-17): v97nI2 + a DINOv2 feature prior (--dino_input), fine-tuned 2+2 epochs on
# the same licensed PandaSet/ZOD night corpus. Post-processing is the v97nI2 night chain, unchanged:
#   warm lamp light -> car lights (from a v93n donor render of the same clip) -> vehicle colour -> steadier -> scene colour
#   -> sign + lane-marking colour from CARLA (night_colour_pass.py, 2026-12-22: red signs / yellow lines were coming out
#      blue-white; Vision Pilot recall unchanged-to-better, 0.742 -> 0.745 over 12 night drives)
# usage: night_dino_recipe.sh <render.mp4> <recorded_dir> <label_dir> <light_dir> <donor.mp4> <out.mp4>
#   render.mp4  = scripts/inference/render_model.sh night carla2real_semantic_v97nID <tag> <town> with DINO=1, after
#                 carla2real/preprocessing/gen_dino_maps.py apply assets/dino/dino_pca_v2.npz <rec>/rgb <phase>_dino <phase>_label
#   donor.mp4   = the same clip rendered by v93n (its car lights are pasted in); light_dir = gen_light_maps output
set -eu
R=$1; REC=$2; L=$3; LIGHT=$4; DON=$5; OUT=$6
P=$(cd "$(dirname "$0")/../.." && pwd)/carla2real/postprocessing
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export FOURCC=${FOURCC:-FFV1}
BLD_SCALE=0.35 WARM_B=30 WARM_A=7 python3 $P/light_warm.py "$R" "$LIGHT" $T/1.mkv "$L"
BODY=0 LO=120 HI=190 MARGIN=14 BEAM=3 EGO=0.45 python3 $P/car_lights_from.py $T/1.mkv "$DON" "$L" $T/2.mkv
CLASSES=52,54,55,56,57,58,59,60,61,62 VEH_MARGIN=0 CMIN=0 GAIN=0.8 STRENGTH=0.9 python3 $P/scene_chroma.py $T/2.mkv "$REC/rgb" "$L" $T/3.mkv
CLS=17,6,3,4,16,30,29,45,15,13,24 ALPHA=0.6 python3 $P/static_stabilize.py $T/3.mkv "$REC/rgb" "$L" $T/4.mkv
VEH_MARGIN=40 CMIN=6 GAIN=0.9 STRENGTH=0.9 python3 $P/scene_chroma.py $T/4.mkv "$REC/rgb" "$L" $T/5.mkv
python3 $P/night_colour_pass.py $T/5.mkv "$REC/rgb" "$L" "$OUT"
