# Trained weights

Nothing in this directory is committed by default. This file explains what the weights are, what
licence they carry, and the three ways to ship them — because the obvious one does not work.

## What they are

| model | file | size | corpus | init |
|---|---|---:|---|---|
| Night, older **v93n** | `carla2real_semantic_v93n_G_fp16.pth` | 350 MB | PandaSet night 4,320 · ZOD night 10,354 | **random (from scratch)** |
| Night baseline model on CARLA 1.0, **v97nI2** (car critic) | `carla2real_semantic_v97nI2_G_fp16.pth` | 350 MB | v97nsc + vehicle-crop discriminator ("car critic"), fine-tuned on the same licensed PandaSet/ZOD night corpus (5,800 frames) | v93n → v97n → v97nsc → v97nI2 |
| Night baseline on CARLA 1.0 since 2026-12-17, **v97nID** (car critic + DINOv2 prior) | `carla2real_semantic_v97nID_G_fp16.pth` | 350 MB | v97nI2 + a 3-channel DINOv2 feature prior (`--dino_input`, basis `assets/dino/dino_pca_v2.npz`), fine-tuned 2+2 epochs on the same licensed PandaSet/ZOD night corpus | v93n → v97n → v97nsc → v97nI2 → v97nID |
| Night model **v97nsc** (renders v97nscLCSW on CARLA 0.9.16) | `carla2real_semantic_v97nsc_G_fp16.pth` | 350 MB | v97n: + 5,735 warm-lamp PandaSet/ZOD frames; v97nsc: + 54 PandaSet night clips and 1,500 ZOD night stills (temporal self-consistency) | v93n → v97n → v97nsc |

The daylight baseline (v98cbvsC5s6, model v98cb) is **not** published: like every daylight model since v90, its
weights descend from checkpoints trained on restricted data (see Licence below), even though every round since
v98 added only licensed data (PandaSet, ZOD, Boreas). Its from-scratch counterpart v92c is ~1 point behind on CIPO and
is the candidate for a first public daylight release.

The generator is 183.5M parameters. At fp32 that is **700 MB per model**; the files above are fp16,
which halves it. `scripts/weights/export_weights.py` does the conversion and reports the largest
relative weight change it caused — measured at **4.2e-04**, an order of magnitude below the 3.9e-03
that one step of an 8-bit pixel represents, so the rendered output is unchanged.

The discriminator (`latest_net_D.pth`, 33 MB) is only needed to resume training and is not shipped.

## Why you cannot simply commit them

GitHub rejects any single file over **100 MB**. Even at fp16 these are three and a half times that.
There are three ways round it and they are not equally good:

| | limit | cost | verdict |
|---|---|---|---|
| **Release asset** | 2 GB per file | free, unmetered downloads | **use this** |
| Git LFS | 100 MB+ per file | free tier is 1 GB storage **and 1 GB/month bandwidth** — one clone of both models is 700 MB, so the second clone in a month fails until you buy a data pack | works, but throttles |
| Commit the raw file | 100 MB | — | rejected by GitHub |

A release asset is how essentially every model repository ships weights, and it keeps the clone of
this repository small for anyone who only wants the code.

### Publishing as a release asset

```bash
bash scripts/weights/export.sh          # writes fp16 copies into weights/
```

Then either drag the `.pth` file onto a new release at
`https://github.com/<you>/CARLAtoreal/releases/new`, or with the `gh` CLI:

```bash
gh release create v1.1 weights/*.pth \
  --title "Night baseline v97nsc (licensed lineage) + v93n" \
  --notes "fp16 generator weights. CC BY-SA 4.0 — see weights/LICENSE."
```

`scripts/weights/fetch.sh` pulls them back down into `pix2pixHD/checkpoints/`.

### If you would rather commit them with Git LFS

```bash
git lfs install
git lfs track "weights/*.pth"
git add .gitattributes weights/*.pth
git commit -m "Add fp16 baseline weights"
```

`.gitattributes` in the repository root already has the tracking rule, so this works as soon as
`git lfs` is installed. Read the bandwidth row above first — LFS objects also cannot be removed
from history without a rewrite.

## Licence — read before publishing

**These weights are CC BY-SA 4.0, not Apache-2.0.**

The code in this repository is Apache-2.0. The weights are not code. They are trained on the
Zenseact Open Dataset, which is **CC BY-SA 4.0**, and share-alike propagates to derivative works.
Whether trained weights are a derivative of their training data is legally unsettled; publishing
them under a permissive licence assumes the answer, and assuming it in your own favour is not the
safe direction. `weights/LICENSE` states CC BY-SA 4.0 for exactly that reason.

PandaSet's Dataset Terms add conditions that survive into derived data: attribute Scale AI and
Hesai, do not use their names or logos beyond attribution, and do not use the data to identify any
person.

**v93n is the first checkpoint fit to publish.** It was trained from random initialisation
(`scripts/training/train_from_scratch_night.sh`) on PandaSet and ZOD night frames only, so nothing
restricted is in its lineage. Every earlier checkpoint is fine-tuned from models that saw Mapillary,
Cityscapes, Dark Zurich or video of unestablished licence, and stays unpublished. **v97nsc** (current night
baseline model) is fine-tuned from v93n on PandaSet and ZOD only (v93n → v97n → v97nsc), so it inherits the same clean
lineage. See
[Weight provenance](../THIRD_PARTY_NOTICES.md#weight-provenance).
