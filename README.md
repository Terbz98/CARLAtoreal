<p align="center">
  <img src="assets/readme/hero.svg" width="100%" alt="carla2real: author a driving scenario in CARLA, get video a camera-trained perception stack treats like a real feed">
</p>

# carla2real

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-blue.svg" alt="Code licence: Apache 2.0"></a>
  <a href="weights/LICENSE"><img src="https://img.shields.io/badge/Weights-CC_BY--SA_4.0-orange.svg" alt="Weights licence: CC BY-SA 4.0"></a>
  <a href="#weight-provenance"><img src="https://img.shields.io/badge/Fine--tuning_data-openly_licensed-yellow.svg" alt="Fine-tuning data: openly licensed"></a>
  <a href="https://carla.org"><img src="https://img.shields.io/badge/CARLA-0.9.16-lightgrey.svg" alt="CARLA 0.9.16"></a>
</p>

<p align="center">
  <img src="assets/readme/proof.jpg" width="100%" alt="Raw CARLA 1.0 on the left and carla2real on the right: daylight and night in Town10HD">
</p>

<p align="center"><img src="media/demo_sunny.gif" width="100%" alt="Animated: the same drive in CARLA (left) and rendered by carla2real (right)"></p>
<p align="center"><i>Same drive, same camera, same traffic. Left: CARLA. Right: carla2real.</i></p>

## What it is

Perception systems need testing on rare, dangerous scenarios: a car braking hard ahead, a vehicle cutting in, a car
flipping over. Those are cheap to **author** in a simulator and expensive or impossible to **film** on a real road.
But simulator footage doesn't look real, so a perception model trained on real cameras fails on it for the wrong
reasons. carla2real renders any CARLA scenario as camera-like video, so the perception stack is tested on the scenario
and not on the look of the simulator.

## Why it is different

- **The simulator pins the world down.** A label map says "building" but not *which* building, so a plain
  label-to-image model invents a new facade every frame. carla2real also feeds the generator CARLA's depth, edges,
  surface normals and lighting, so the scene stays the same from frame to frame.
- **It takes from CARLA what the labels cannot say.** Finishing passes copy each car's real paint and markings, the
  traffic-sign faces and the ground shadows from the simulator, and steady the distant buildings.
- **It is measured, not eyeballed.** Every model is scored with a camera-trained perception stack against CARLA's
  ground truth, and checked with a real-world driving policy.
- **Openly licensed fine-tuning data.** The current models are fine-tuned on PandaSet, the Zenseact Open Dataset
  and, for daylight, Boreas only. Their starting weights are older; see [weight provenance](#weight-provenance).

## Results

<p align="center">
  <img src="assets/readme/results.svg" width="100%" alt="Bar chart of lead-vehicle detection, raw CARLA vs carla2real; the same numbers are in the table below">
</p>

Measured with an external perception stack against CARLA ground truth, five towns of 1000 frames each, plus four
scripted crash scenarios. CIPO recall is how reliably the closest in-path object is detected (higher is better).

| | Raw CARLA | carla2real | |
|---|---:|---:|---|
| ☀️ Daylight CIPO recall | 0.546 | **0.876** (v98cbvsC5s6) | Town04: 0.12 → 0.997; a third less flicker than v98scvs |
| 🌙 Night CIPO recall | 0.885 | **0.888** (v97nscLCSW) | fewer false alarms (0.36 vs 0.40), smaller range error |
| 💥 Crash scenarios, day (4) | 0.18 / 0.12 / 0.25 / 0.17 | **0.54 / 0.22 / 0.94 / 0.86** | rear-end / cut-in / car flipping ahead / ego flipping |
| 🌙 Crash scenarios, night (4) | 0.49 / 0.18 / 0.89 / 0.52 | **0.49 / 0.19 / 0.93 / 0.53** | same four scenarios recorded at night |
| 🗺️ Unseen towns | Town07 0.08 · dense Town05 0.37 · Town07 night **0.62** | **0.76 · 0.60** · 0.54 | towns the models were never tuned on; night generalises less well |

*Correction (2026-11-01): an earlier version of this table reported raw CARLA at 0.588 (day) and 0.822 (night). Those
raw clips had their red and blue channels swapped; the numbers above are re-measured on correctly coloured clips.*

### CARLA 1.0 (Unreal Engine 5.8)

CARLA 1.0 renders far more realistically than 0.9.16, so the gap carla2real adds is smaller, and the 0.9.16 daylight
post-processing chain cost recall on it.

Measured on 12 new 1000-frame drives recorded with the fixed recorder (see the details), same perception stack and ground
truth. CIPO recall (higher is better):

| CIPO recall, CARLA 1.0 | Town10HD | Town05 | Town03 | Town06 | Town04 | Town07 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| ☀️ raw CARLA 1.0 | 0.879 | 0.672 | 0.779 | 0.725 | **0.789** | **0.746** | 0.765 |
| ☀️ carla2real (version 3 + vehicle pass) | **0.921** | **0.692** | **0.785** | **0.878** | 0.665 | 0.679 | **0.770** |
| 🌙 raw CARLA 1.0 | 0.816 | 0.432 | 0.891 | 0.992 | 0.491 | 0.202 | 0.637 |
| 🌙 carla2real (v97nI2, previous night baseline) | 0.826 | 0.524 | 0.940 | **1.000** | **0.643** | **0.384** | 0.720 |
| 🌙 carla2real (v97nID, DINOv2 prior + sign/line colour) | **0.830** | **0.548** | **0.945** | **1.000** | 0.638 | 0.381 | **0.724** |

*These recalls count any reported lead vehicle. Under a stricter score that also checks the distance and false alarms,
there is no proven difference from raw CARLA 1.0 yet, day or night; see "How far to trust these numbers" in the details.*

<details>
<summary><b>CARLA 1.0 details: baselines, second drive, driving policy, crash scenarios, open issues</b></summary>

The CARLA 1.0 baselines are: **daylight "version 3 + vehicle pass"** (v98i2
render, road shadows, degrain, two steadying passes, per-car CARLA paint and livery, CARLA's own lane lines and sidewalk
kept; [`scripts/carla1/sunny_v3_recipe.sh`](scripts/carla1/sunny_v3_recipe.sh)) and **night v97nID** (v97nI2 plus a
DINOv2 feature prior, `--dino_input`, through the full night chain, then CARLA's colour on traffic signs and lane
markings so a red YIELD sign stays red and a yellow centre line stays yellow at night;
[`scripts/carla1/night_dino_recipe.sh`](scripts/carla1/night_dino_recipe.sh)). Running CARLA 1.0 on Ubuntu 20.04 without sudo is described in [`scripts/carla1/`](scripts/carla1/).

A second, independent drive per town (12 more 1000-frame clips) gives the same picture: daylight raw 0.807 →
**0.892** (wins all six towns, including Town04 0.937 → 0.967 and Town07 0.580 → 0.820), night raw 0.652 → 0.751 with
v97nI2 and **0.767** with v97nID + sign/line colour. Adding the DINOv2 prior
to the daylight model gave no gain (0.770 → 0.770 and 0.892 → 0.889), so daylight stays on v98i2.

**How far to trust these numbers (2026-12-22).** Over all 24 drives, with a paired bootstrap over clips and 50-frame
blocks, the recall gain over raw CARLA 1.0 is +0.10 at night (95% range +0.04 to +0.18) and +0.05 in daylight (−0.02 to
+0.11, not conclusive). The night steps v97nI2 → v97nID (+0.008) and + sign/line colour (+0.003) are **within noise**;
the colour step is kept because it fixes visibly wrong colours, not for its score. False alarms are slightly higher than
on raw CARLA (daylight 0.46 vs 0.43, night 0.24 vs 0.19).

This recall also only asks whether *a* lead vehicle was reported, not whether it was the right one. A stricter score
([`export_gt2.py`](carla2real/evaluation/export_gt2.py), [`score_vp2.py`](carla2real/evaluation/score_vp2.py)) uses true
depth and the path actually driven, requires the reported distance to match (2 m or 20%), and counts false alarms (F1,
higher is better). On the same 24 drives there is **no proven difference** from raw CARLA 1.0: daylight 0.781 → 0.804
(−0.04 to +0.08), night 0.626 → 0.627 (−0.09 to +0.09). More drives are being recorded to narrow this down.

AlpaSim v2 fair score on the same drives (VaVAM plan vs the path actually driven at 3 s, metres, lower is better):
daylight raw 5.77 → **4.90**, night raw 6.77 → **6.16** with v97nI2 and **6.17** with v97nID (both better than raw in all
six night towns).
Crash scenarios on CARLA 1.0 (rear-end / cut-in / car flipping ahead / ego flipping; daylight runs used the earlier full
chain + kept lane lines), raw → carla2real: day 0.48 / 0.13 / 0.86 / 0.79 → **0.55 / 0.23 / 0.90 / 0.83**; night
0.20 / 0.00 / 0.59 / 0.32 → **0.47 / 0.01 / 0.90 / 0.79**.

*Recorder fix (2026-12-04): the town recorder used to read the instance camera only on saved frames, so after the first
skipped tick every instance map lagged behind the image and the instance-edge input showed out-of-date car outlines.
Fixed in `carla2real/recording/record_town_auto.py`; the table above is from re-recorded drives. On the earlier drives
night lost Town03 and Town04; on the corrected ones it wins every town.* Open issues: daylight Town04 (close vans and
trucks) and Town07 (cyclists) are detected but not judged in-path as often as on raw CARLA 1.0.

</details>

### Driving policy and compression

**A real-world driving policy behaves on our video more like it does on real footage.** VaVAM (see
[`alpasim/`](alpasim/)) on 103 real PandaSet drives plans about 78% of the distance actually driven over the next 3 s.
On raw CARLA it plans only 64% (far more cautious, treating the simulator as unfamiliar); on carla2real daylight 70%.
The policy is used as an accuracy check: its plan is scored against the path the car actually drove, not against its
plan on raw CARLA, which would make raw CARLA perfect by definition.

**Video compression matters.** Each post-processing stage re-encodes the clip; with lossy mp4v at every stage, Town03
detection fell from 0.937 to 0.911 after a single extra re-encode. Set `FOURCC=FFV1` to make every stage lossless
(`carla2real/common/vidcodec.py`).

## How it works

<p align="center">
  <img src="assets/readme/pipeline.svg" width="100%" alt="Pipeline: CARLA scenario, then labels plus depth, edges, normals and lighting, then the pix2pixHD generator, then finishing passes, giving 1920x960 video scored by a perception stack">
</p>

## Getting started

<details>
<summary><b>Step 1. Install</b></summary>

Requires [CARLA 0.9.16](https://carla.org) and Python 3.10+, with an NVIDIA GPU for rendering.

```bash
git clone https://github.com/Terbz98/CARLAtoreal.git
cd CARLAtoreal
pip install -r requirements.txt
python3 scripts/init_asset_dirs.py
```

Bulk data lives outside the repository. Either accept the defaults (`./datasets`, `./output`) or point
`CARLA2REAL_DATA` and `CARLA2REAL_OUT` somewhere with space. A five-town run is tens of GB.

</details>

<details>
<summary><b>Step 2. Get the model weights</b></summary>

Weights are **not published yet**: this repository has no release. Four night models (v93n, v97nsc, v97nI2 and v97nID)
descend only from openly licensed data and are planned as release assets (350 MB each). The daylight models are held
back, because their lineage includes research-only data (see [weight provenance](#weight-provenance)). Once a release
exists, this fetches the four night models:

```bash
bash scripts/weights/fetch.sh
```

They are licensed **CC BY-SA 4.0**, which is different from the code. See [`weights/README.md`](weights/README.md).

</details>

<details>
<summary><b>Step 3. Record a scenario in CARLA</b></summary>

```bash
# start CARLA (headless)
~/carla/CARLA_0.9.16/CarlaUE4.sh -RenderOffScreen -world-port=2000 &

# record 1000 frames of Town05 in daylight
python3 -m carla2real.recording.record_town_auto \
  --town Town05 --weather sunny --outname Town05_sunny_inst
```

This writes RGB frames, semantic labels and a speed log to `$CARLA2REAL_DATA/recorded_Town05_sunny_inst/`.

</details>

<details>
<summary><b>Step 4. Render it photorealistic</b></summary>

```bash
# daylight
TEXTURE=1 bash scripts/inference/render_model.sh sunny \
  carla2real_semantic_v90 v90 Town05

# night (v93n: trained from scratch on licensed data; weights not released yet)
bash scripts/inference/render_model.sh night \
  carla2real_semantic_v93n v93n Town05
# then a subtle warm tint on the light sources (sodium-lamp look)
python3 -m carla2real.postprocessing.warm_lights <in.mp4> <out.mp4>
```

Daylight needs more steps, which is where a large part of the quality comes from. The current baseline **v98f**:

```bash
# 0. soften CARLA's tree geometry before rendering (removes the low-poly pines' "brush streaks")
python3 -m carla2real.postprocessing.veg_soften_inputs <labels_root> <softened_root> test_Town05_sunny_inst_gt
DRR=<softened_root> TEXTURE=1 bash scripts/inference/render_model.sh sunny carla2real_semantic_v98 v98s Town05

# 1. colour grading, then ground shadows from CARLA (HALOFIX=1: no bright rim of road around cars)
TAG=v98sq BASE_TAG=v98s COLOUR_SRC=v50m bash experiments/delivery/make_v50r.sh
HALOFIX=1 python3 -m carla2real.postprocessing.deepen_road_shadows <in.mp4> <carla_rgb/> <labels/> <out.mp4> 2.5

# 2. take from CARLA what the label map cannot say
python3 -m carla2real.postprocessing.vehicle_pass <in.mp4> <carla_rgb/> <labels/> <out.mp4>   # paint, livery, shading
python3 -m carla2real.postprocessing.sign_pass    <in.mp4> <carla_rgb/> <labels/> <out.mp4>   # traffic-sign faces

# 3. clean-up
python3 -m carla2real.postprocessing.car_edge_derim <in.mp4> <labels/> <out.mp4>              # no halo around cars
python3 -m carla2real.postprocessing.far_stabilize  <in.mp4> <labels/> <depth/> <out.mp4>     # steady distant facades
```

The finished 1920×960 video lands in `$CARLA2REAL_OUT/`.

</details>

<details>
<summary><b>Step 5 (optional). Score it against ground truth</b></summary>

If you have a perception stack, point `PERCEPTION_ROOT` at it and compare its output on the generated video against
CARLA's ground truth:

```bash
python3 -m carla2real.evaluation.score_vp <gt.json> <perception.log> --json out.json
```

Feed it **1024×512**, not the full 1920×960. Lateral accuracy is several times worse at the larger size.

</details>

## Models

The current model for each condition:

| Condition | Model | CIPO recall ↑ | Lane error ↓ | Training data |
|---|---|---|---|---|
| ☀️ Daylight | **v98cbvsC5s6** | 0.876 | **0.194 m** | v98sc + facade colour hints + 781 colourful ZOD stills + 3,760 Boreas frames; painted walls; steadier pass (weights not published: restricted data in its lineage) |
| 🌙 Night | **v97nscLCSW** | **0.888** | 0.229 m | v97nscLCS + building colours from CARLA (weights: planned release asset `carla2real_semantic_v97nsc_G_fp16.pth`) |

<details>
<summary><b>Earlier models</b></summary>

| Condition | Model | CIPO recall ↑ | Lane error ↓ | Training data |
|---|---|---|---|---|
| ☀️ Daylight, previous | v98scvs | **0.879** | 0.195 m | v98 + temporal self-consistency on PandaSet sequences |
| ☀️ Daylight, older | v98f | 0.869 | 0.201 m | PandaSet + ZOD + ZOD nature frames (fine-tuned) |
| ☀️ Daylight, older | v90dv | 0.877 | 0.197 m | PandaSet + ZOD (fine-tuned) |
| ☀️ Daylight, no vehicle pass | v90d | **0.894** | 0.191 m | PandaSet + ZOD (fine-tuned) |
| 🌙 Night, previous | v97nscLCS | 0.887 | 0.240 m | v97n + temporal self-consistency on PandaSet night clips; true car colours; steadier pass |
| 🌙 Night, older | v97nL30fL | 0.880 | 0.223 m | v97nL30f, every stage saved lossless |
| 🌙 Night, older | v97nL30f | 0.864 | 0.230 m | v93n fine-tuned with warm-lamp PandaSet + ZOD frames |
| 🌙 Night, older | v93n | 0.710 | 0.221 m | PandaSet + ZOD (**trained from scratch**) |
| 🌙 Night, older | v79 | **0.888** | 0.226 m | PandaSet + ZOD (fine-tuned, not published) |

</details>

<details>
<summary><b>How the daylight and night baselines were chosen</b></summary>

The daylight baseline is **v98cbvsC5s6** (2026-11-17), chosen by eye. Starting from v98scvs it fixes the muddy, grey
facades and the remaining flicker. The model is v98sc fine-tuned in three licensed rounds: a local colour hint on
buildings, walls and banners in the chroma input (`gen_chroma_maps.py --stuff`; before, facades got "no opinion" and
came out overcast grey), then 781 sunny, colourful ZOD stills, then 3,760 frames of Boreas daylight video (CC BY 4.0,
`scripts/data/fetch_boreas_sunny.py`, `scripts/training/build_temporal_boreas.py`). After the colour-keeping chain below,
two extra steps: facade colour from CARLA where CARLA is colourful, kept off the 40 px around each vehicle, and a second
steadying pass that also covers the road:

```bash
VEH_MARGIN=40 CMIN=6 GAIN=0.9 STRENGTH=0.9 python -m carla2real.postprocessing.scene_chroma \
  chain.mp4 <carla_rgb_dir> <label_dir> walls.mp4
CLS=17,6,3,4,16,30,29,45,15,13,24 ALPHA=0.6 \
  python -m carla2real.postprocessing.static_stabilize walls.mp4 <carla_rgb_dir> <label_dir> v98cbvsC5s6.mp4
```

Detection is 0.876 (v98scvs 0.879, within noise; Town03, which ends in a tunnel, is its weak town at 0.855), flicker
against CARLA on Town10HD falls from 2.44 / 2.93 / 1.45 to 1.78 / 2.60 / 1.19 (buildings / vegetation / road; road is now
steadier than CARLA's own 1.71), and the AlpaSim accuracy check improves from 6.92 m to 6.32 m. For crash clips where our
own car flips, `carla2real.postprocessing.roll_switch` hands over to the v98scvs recipe while the camera rolls
(ego-flip detection 0.68 → 0.84).

The previous daylight baseline was **v98scvs** (2026-11-03), chosen by eye. It adds **temporal self-consistency**: v98 is
fine-tuned (two epochs, licensed PandaSet video, 82 daytime scenes) with an extra penalty wherever its frame differs from
its own previous frame warped by optical flow. The generator stays single-frame (it never sees its own output, so none
of the ghosting of earlier temporal models). It is rendered losslessly through the colour-keeping chain below, with
distant buildings steadied using CARLA's own motion. Against the previous output (v98fnb), building flicker halves (4.73 → 2.44 vs
CARLA's 1.22) and detection rises (0.871 → 0.879). Train it with `--self_consistency --lambda_temporal 10` on a corpus
built by `scripts/training/build_temporal_pandaset.py`.

The previous daylight baseline was **v98f** (2026-10-15), chosen by eye: v90 fine-tuned with 2,296 extra green, leafy ZOD frames,
rendered from tree-softened CARLA geometry, with CARLA sign faces, halo-free vehicle edges and stabilised distant
facades. A real-world driving policy (VaVAM, see [`alpasim/`](alpasim/)) plans more like it does on raw CARLA on v98
than on v90 (five-town plan agreement 1.28 vs 1.30). The previous baseline was **v90dv**. The vehicle pass restores what the label map never
told the model, such as an ambulance's markings and each car's real paint colour, and it fixes cars
the model used to paint in two tones. It costs about 1.7 points of detection recall against v90d,
which has the highest score this project has produced. Use v90d when the perception number matters
more than appearance. The numbers come from the perception stack reading the rendered video and
being compared against what CARLA knows was actually there.

v90 is fine-tuned on PandaSet (all three forward cameras, daylight frames only, colour-matched) and
10,000 ZOD frames.

The night baseline is **v97nscLCSW** (2026-11-17): v97nscLCS plus building colours from CARLA (the same `scene_chroma`
step as daylight; detection 0.888, unchanged AlpaSim). v97nscLCS (2026-11-13) was the first night version that beats raw CARLA (0.887 vs 0.885) and
that halves night flicker (building 2.71 → 1.30, road 1.59 → 0.84 on Town10HD). Three changes on top of v97nL30fL:
the v97n model fine-tuned with temporal self-consistency on 54 licensed PandaSet night clips plus 1,500 ZOD night stills
(`scripts/training/build_temporal_pandaset_night.py`, then `train_generic.sh` with `--light_input --self_consistency
--lambda_temporal 10`, 1+1 epochs at lr 2e-5); each car's true colour taken from CARLA, because the model painted red
cars almost black and colour is what lifted Town03 night detection from 0.626 to 0.673; and a second steadying pass
that also covers the road:

```bash
# after the light_warm and car_lights_from steps below
CLASSES=52,54,55,56,57,58,59,60,61,62 VEH_MARGIN=0 CMIN=0 GAIN=0.8 STRENGTH=0.9 \
  python -m carla2real.postprocessing.scene_chroma v97nscL.mp4 <carla_rgb_dir> <label_dir> colours.mp4
CLS=17,6,3,4,16,30,29,45,15,13,24 ALPHA=0.6 \
  python -m carla2real.postprocessing.static_stabilize colours.mp4 <carla_rgb_dir> <label_dir> v97nscLCS.mp4
```

The previous night baseline was **v97nL30fL** (2026-11-03): the v97nL30f recipe below with every stage written lossless (`FOURCC=FFV1`), which lifts night detection from 0.864 to 0.880. v97nL30f (2026-10-29) was chosen by eye: the v97n model (v93n fine-tuned with 5,735 licensed
frames of warm sodium street lighting), then a sodium tint only where CARLA's street lamps light the scene (building
fronts at about a third of it, lane markings and vehicles excluded), with vehicle lamps and the light they throw onto
the road taken from v93n so they stay white, while each car body keeps its own colour. Commands:

```bash
WARM_B=30 WARM_A=7 BLD_SCALE=0.35 python -m carla2real.postprocessing.light_warm \
  v97n.mp4 <light_dir> lamps.mp4 <label_dir>
BODY=0 LO=120 HI=190 MARGIN=14 BEAM=3 EGO=0.45 python -m carla2real.postprocessing.car_lights_from \
  lamps.mp4 v93n.mp4 <label_dir> v97nL30f.mp4
```

AlpaSim plan agreement over five night towns: 1.18 (v93n 1.15). The previous night baselines were v97nL30d and, before it, **v93n** (chosen by eye over v79). It is the first model trained from random
initialisation on licensed data only, so its weights can be published. It scores lower on CIPO than
v79, mostly on one town (Town04, a motorcyclist rendered too dark); longer-trained versions of it
(v95n, v96n) reach 0.84 but were not preferred visually.

</details>

## Licensing at a glance

| | Licence | Commercial use |
|---|---|---|
| Code | Apache 2.0 | ✅ |
| Model weights | CC BY-SA 4.0 | ✅ with share-alike |
| Training data | [PandaSet](https://pandaset.org) CC BY 4.0 · [ZOD](https://zod.zenseact.com) CC BY-SA 4.0 · [Boreas](https://www.boreas.utias.utoronto.ca) CC BY 4.0 | ✅ |

Weights are share-alike because ZOD is, and trained weights are treated as a derivative of their training data. Full
detail in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### Weight provenance

The **night** model v93n was trained from random initialisation on PandaSet and ZOD only, so its weights can be
released; no release has been made yet. The **daylight** baseline is fine-tuned, not trained from
scratch. Its final training data is PandaSet, ZOD and Boreas only, but its starting weights come from a chain of earlier
checkpoints:

- **Daylight** v90 descends from v75, v73 and v50, which trained on Mapillary Vistas (non-commercial), Cityscapes
  (research only) and driving video whose licence was never established.
- The previous night baseline v79 descends from v76, v69, v51 and v47, which trained on Dark Zurich and night driving
  video of the same unestablished provenance.

If trained weights count as a derivative of their training data, which is the reasoning this project already applies
to ZOD's share-alike, then these checkpoints carry those restrictions. **For that reason they are not published.** A
daylight model trained from scratch (v92c, `scripts/training/train_from_scratch_sunny.sh`) exists and is about one
CIPO point behind v90dv.

## Documentation

| | |
|---|---|
| [Pipeline reference](docs/PIPELINE.md) | Every stage in detail, and the measurements behind each decision |
| [Inference flow audit](docs/INFERENCE_FLOW.md) | Traced data flow and known gaps |
| [Asset guide](docs/ASSET_DOWNLOADS.md) | What to download and where it goes |
| [Datasets](datasets/README.md) | Training corpora, download links and licences |
| [Experiment history](docs/EXPERIMENTS.md) | What was tried, what failed, and why |

> **Status:** this is a research project, not a packaged product. The commands above are the documented recipes; some
> preprocessing stages are still being reconnected after a restructure. See the
> [inference flow audit](docs/INFERENCE_FLOW.md) for exactly which.

## Acknowledgements

Built on [pix2pixHD](https://github.com/NVIDIA/pix2pixHD) (NVIDIA), [CARLA](https://carla.org),
[Mask2Former](https://github.com/facebookresearch/Mask2Former) and [MoGe](https://github.com/microsoft/MoGe).
Developed at ITRI.
