#!/usr/bin/env python3
"""Rebuild the README proof board (assets/readme/proof.jpg) and demo GIF (media/demo_sunny.gif) from delivered clips.

  usage: make_readme_media.py <day_raw.mp4> <day_ours.mp4> <night_raw.mp4> <night_ours.mp4> <repo_root>
         [--title "CARLA 1.0 - Town10HD"] [--day-frame 200] [--night-frame 300] [--gif-start 240] [--gif-end 417] [--gif-step 3]

Proof board: two rows (daylight, night), each raw CARLA | carla2real with a title bar, 1992 px wide.
GIF: the daylight drive, raw | carla2real, 804 px wide, every gif-step-th frame, 80 ms per frame.
"""
import argparse, os
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('day_raw'); ap.add_argument('day_ours'); ap.add_argument('night_raw'); ap.add_argument('night_ours'); ap.add_argument('repo')
ap.add_argument('--title', default='Town10HD'); ap.add_argument('--day-frame', type=int, default=200); ap.add_argument('--night-frame', type=int, default=300)
ap.add_argument('--gif-start', type=int, default=240); ap.add_argument('--gif-end', type=int, default=417); ap.add_argument('--gif-step', type=int, default=3)
a = ap.parse_args()
BG = (13, 17, 23); GREY = (160, 166, 175); WHITE = (230, 233, 237); GOLD = (240, 190, 60)

def font(sz, bold=False):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',):
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

def frame(path, i):
    c = cv2.VideoCapture(path); c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, x = c.read()
    if not ok: raise SystemExit(f'cannot read frame {i} of {path}')
    return Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))

def row(raw, ours, label, W, PW, PH, BAR, F, FB):
    r = Image.new('RGB', (W, BAR + PH), BG); d = ImageDraw.Draw(r); g = (W - 2 * PW) // 3
    r.paste(raw.resize((PW, PH), Image.LANCZOS), (g, BAR)); r.paste(ours.resize((PW, PH), Image.LANCZOS), (2 * g + PW, BAR))
    d.text((g, BAR // 2), label, font=FB, fill=WHITE, anchor='lm')
    d.text((g + PW, BAR // 2), 'raw CARLA', font=F, fill=GREY, anchor='rm')
    d.text((2 * g + 2 * PW, BAR // 2), 'carla2real', font=FB, fill=GOLD, anchor='rm')
    return r

# proof board
W, PW, BAR = 1992, 960, 56; PH = PW // 2
top = row(frame(a.day_raw, a.day_frame), frame(a.day_ours, a.day_frame), f'DAYLIGHT  —  {a.title}', W, PW, PH, BAR, font(24), font(26, True))
bot = row(frame(a.night_raw, a.night_frame), frame(a.night_ours, a.night_frame), f'NIGHT  —  {a.title}', W, PW, PH, BAR, font(24), font(26, True))
board = Image.new('RGB', (W, top.height + bot.height + 16), BG); board.paste(top, (0, 0)); board.paste(bot, (0, top.height + 8))
os.makedirs(f'{a.repo}/assets/readme', exist_ok=True); board.save(f'{a.repo}/assets/readme/proof.jpg', quality=88)

# GIF
GW, GPW, GBAR = 804, 396, 26; GPH = GPW // 2
frames = []
cr, co = cv2.VideoCapture(a.day_raw), cv2.VideoCapture(a.day_ours)
for i in range(a.gif_start, a.gif_end + 1, a.gif_step):
    cr.set(cv2.CAP_PROP_POS_FRAMES, i); co.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok1, x = cr.read(); ok2, y = co.read()
    if not (ok1 and ok2): break
    raw = Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)); ours = Image.fromarray(cv2.cvtColor(y, cv2.COLOR_BGR2RGB))
    frames.append(row(raw, ours, '', GW, GPW, GPH, GBAR, font(13), font(14, True)).quantize(colors=256, method=Image.MEDIANCUT))
os.makedirs(f'{a.repo}/media', exist_ok=True)
frames[0].save(f'{a.repo}/media/demo_sunny.gif', save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
print(f'proof board {board.size}, GIF {len(frames)} frames {frames[0].size}')
