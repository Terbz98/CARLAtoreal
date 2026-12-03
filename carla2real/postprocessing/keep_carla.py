#!/usr/bin/env python3
"""Keep what CARLA 1.0 (UE5) already renders well: copy raw CARLA pixels back into our frames for chosen CARLA
semantic classes (default 24 = road lines, so the yellow centre line stays yellow), with a soft edge.

usage: keep_carla.py <ours.mp4> <carla_raw.mp4> <recorded_dir> <out.mp4>
env:   TAGS=24        comma list of CARLA semantic tags to take from CARLA (e.g. 24,2 = lines + sidewalk)
       FEATHER=3      mask blur radius in px at 1920x960
       STRENGTH=1.0   1 = full CARLA pixel, 0.5 = half blend
Frames are matched by index; the semantic PNGs are read from <recorded_dir>/semantic (tag in channel 0 via cv2).
"""
import os, sys, glob
import cv2, numpy as np

ours, raw, rec, out = sys.argv[1:5]
tags = [int(t) for t in os.environ.get('TAGS', '24').split(',')]
feather = int(os.environ.get('FEATHER', '3')); strength = float(os.environ.get('STRENGTH', '1.0'))
sem = sorted(glob.glob(f'{rec}/semantic/*.png'))
a, b = cv2.VideoCapture(ours), cv2.VideoCapture(raw)
fps = a.get(cv2.CAP_PROP_FPS) or 30
W, H = int(a.get(3)), int(a.get(4))
w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*os.environ.get('FOURCC', 'FFV1')), fps, (W, H))
n = 0; cover = 0.0
while True:
    ok1, x = a.read(); ok2, y = b.read()
    if not (ok1 and ok2) or n >= len(sem): break
    tag = cv2.resize(cv2.imread(sem[n])[:, :, 0], (W, H), interpolation=cv2.INTER_NEAREST)
    m = np.isin(tag, tags).astype(np.float32)
    if feather > 0: m = cv2.GaussianBlur(m, (0, 0), feather)
    m = (np.clip(m, 0, 1) * strength)[..., None]
    if y.shape[:2] != (H, W): y = cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA)
    w.write((x * (1 - m) + y * m).astype(np.uint8)); cover += float(m.mean()); n += 1
w.release()
print(f'wrote {out}: {n} frames, CARLA pixels kept for tags {tags} (mean cover {cover / max(1, n):.1%})')
