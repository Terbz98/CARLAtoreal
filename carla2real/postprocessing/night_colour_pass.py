#!/usr/bin/env python3
"""Night colour fix (2026-12): the night chain turns a red YIELD sign blue/white (C3 Town07) and the yellow centre line
white (C3 Town10HD). Both colours exist in the CARLA frame of the same instant.

  signs   (Mapillary 50, traffic-sign front): sign_pass.process -- CARLA's sign face, brightness-matched to the
          render's exposure in a ring around the sign (SIGN_STRENGTH, default 0.9)
  markings (Mapillary 24, lane marking): COLOUR ONLY -- our Lab lightness is kept, a/b taken from CARLA, so a yellow
          line turns yellow without changing how bright the paint is against the road (LINE_STRENGTH, default 1.0;
          CHROMA_GAIN scales CARLA's a/b, default 1.0)
Feathered 1 px.  usage: night_colour_pass.py <in.mp4> <carla_rgb_dir> <label_dir> <out> | --frame N ... <out.png>"""
import os, sys, glob, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sign_pass
from carla2real.common.vidcodec import fourcc_for
os.environ.setdefault('STRENGTH', os.environ.get('SIGN_STRENGTH', '0.9'))
sign_pass.S = float(os.environ.get('SIGN_STRENGTH', '0.9'))
LS = float(os.environ.get('LINE_STRENGTH', '1.0')); CG = float(os.environ.get('CHROMA_GAIN', '1.0'))
LINE = [24]


def process(im, car, lab):
    im = sign_pass.process(im, car, lab)
    m = np.isin(lab, LINE).astype(np.float32)
    if m.sum() < 30: return im
    A = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); C = cv2.cvtColor(car, cv2.COLOR_BGR2LAB).astype(np.float32)
    w = (cv2.GaussianBlur(m, (0, 0), 1.0) * LS)[..., None]
    T = A.copy(); T[..., 1:] = 128 + (C[..., 1:] - 128) * CG
    out = A * (1 - w) + T * w
    return cv2.cvtColor(np.clip(np.round(out), 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


if __name__ == '__main__':
    a = sys.argv[1:]; one = None
    if a[0] == '--frame': one, a = int(a[1]), a[2:]
    IN, RGBD, LABD, OUT = a[:4]
    rgbs = sorted(glob.glob(os.path.join(RGBD, '*.png'))); labs = sorted(glob.glob(os.path.join(LABD, '*.png')))
    cap = cv2.VideoCapture(IN); W, H = int(cap.get(3)), int(cap.get(4))
    if one is not None:
        cap.set(1, one); cv2.imwrite(OUT, process(cap.read()[1], *sign_pass.load(rgbs, labs, one, W, H))); sys.exit(0)
    vw = cv2.VideoWriter(OUT, fourcc_for(OUT), cap.get(5) or 30, (W, H)); n = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        vw.write(process(f, *sign_pass.load(rgbs, labs, n, W, H)) if n < min(len(rgbs), len(labs)) else f); n += 1
    vw.release(); print(f'wrote {OUT}: {n} frames (night sign faces + line colour from CARLA)')
