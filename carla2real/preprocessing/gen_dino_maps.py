#!/usr/bin/env python3
"""DINOv2 feature prior for --dino_input (night baseline v97nID, 2026-12).

DINOv2 ViT-S/14 (facebook/dinov2-small, Apache-2.0, models_ext/dinov2-small) patch features,
image resized to 896x448 -> a 64x32 grid of 384-d tokens, projected onto 3 PCA components and
written as an RGB PNG (component k -> channel k, mapped to [0,255] with FIXED 1st/99th
percentiles from the fit, never per frame, so the channel does not breathe over a clip).
Coarse by construction (one value per 14x14 source pixels, bilinear up) so it can steer layout
and object identity but cannot carry photo texture.

  fit:   gen_dino_maps.py fit <pca.npz> <img_dir>[:N] [<img_dir>[:N] ...]
         PCA fitted on N random images per dir (default 400); mix real corpus + CARLA frames so
         the components describe both domains. The per-token-POSITION mean is removed first
         (stored as mu, 32x64x384), else the top components just encode height in the frame.
  The released basis is assets/dino/dino_pca_v2.npz; refitting changes the encoding the weights expect.
  apply: gen_dino_maps.py apply <pca.npz> <img_dir> <out_dir> <size_ref_dir>
         one PNG per image, named <stem>.png, at HALF the size of the matching file in
         size_ref_dir (the label dir; same aspect, the loader rescales to loadSize anyway).
         Skips files already written."""
import os, sys, glob, numpy as np, torch
from PIL import Image
from transformers import Dinov2Model
# DINOv2-small, Apache-2.0. A Hugging Face id (downloads on first use) or a local copy of facebook/dinov2-small.
MD = os.environ.get('DINOV2', 'facebook/dinov2-small')
W, H = 896, 448
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
dev = 'cuda'
net = Dinov2Model.from_pretrained(MD).to(dev).eval().half()

def imgs(d):
    return sorted(p for p in glob.glob(f'{d}/*') if p.lower().endswith(('.jpg', '.jpeg', '.png')))

@torch.no_grad()
def feats(paths):
    x = np.stack([(np.asarray(Image.open(p).convert('RGB').resize((W, H), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
                  for p in paths])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).to(dev).half()
    t = net(pixel_values=x).last_hidden_state[:, 1:]            # drop CLS -> B x (32*64) x 384
    return t.float().reshape(len(paths), H // 14, W // 14, -1).cpu().numpy()

def batches(L, n=16):
    for i in range(0, len(L), n): yield L[i:i + n]

if sys.argv[1] == 'fit':
    out = sys.argv[2]; rng = np.random.default_rng(0); X = []
    for a in sys.argv[3:]:
        d, n = (a.rsplit(':', 1) + ['400'])[:2] if ':' in a else (a, '400')
        P = imgs(d); P = [P[i] for i in rng.permutation(len(P))[:int(n)]]
        for b in batches(P): X.append(feats(b))
        print(f'  {d}: {len(P)} images')
    X = np.concatenate(X)                                   # N x 32 x 64 x 384
    mu = X.mean(0)                                          # PER-POSITION mean: DINO tokens carry
    X = (X - mu).reshape(-1, 384)[::7]                      # strong position terms (v1's PCs were
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)   # mostly 'height in frame')
    C = Vt[:3]; Y = X @ C.T
    lo, hi = np.percentile(Y, 1, 0), np.percentile(Y, 99, 0)
    np.savez(out, mu=mu, C=C, lo=lo, hi=hi)
    print(f'PCA on {len(X)} tokens; explained {(S[:3]**2 / (S**2).sum()).round(3)} (position mean removed); -> {out}')
else:
    pca, src, od, ref = sys.argv[2:6]; z = np.load(pca); os.makedirs(od, exist_ok=True)
    P = [p for p in imgs(src) if not os.path.exists(f'{od}/{os.path.splitext(os.path.basename(p))[0]}.png')]
    rs = {}
    for b in batches(P):
        F = feats(b)
        for p, f in zip(b, F):
            s = os.path.splitext(os.path.basename(p))[0]
            r = f'{ref}/{s}.png'
            if not os.path.exists(r):
                continue
            if r not in rs:
                rs = {r: Image.open(r).size}
            w, h = rs[r]
            y = ((f - z['mu']) @ z['C'].T - z['lo']) / (z['hi'] - z['lo'])
            im = Image.fromarray((y.clip(0, 1) * 255).astype(np.uint8)).resize((w // 2, h // 2), Image.BILINEAR)
            im.save(f'{od}/{s}.png')
    print(f'{len(os.listdir(od))} maps in {od} ({len(P)} new)')
