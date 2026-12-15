"""Smoke test: draws its own clips and song, runs the whole pipeline at quarter size. No footage needed.
python tests/smoke.py"""
import os, sys, subprocess, tempfile, wave, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from flowcut import audio

d = tempfile.mkdtemp(prefix='flowcut_'); clips = os.path.join(d, 'clips'); os.makedirs(clips)
rng = np.random.default_rng(1)
for k in range(6):                       # dark plates with a few moving lights
    W, H, fps = 640, 360, 30; vw = cv2.VideoWriter(os.path.join(clips, 'night_%02d.mp4' % k), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    pts = rng.random((5, 2)) * [W, H]; v = (rng.random(2) - .5) * 14
    for i in range(fps * 4):
        im = np.full((H, W, 3), 14 + 6 * k, np.uint8)
        for j, p in enumerate(pts):
            q = (p + v * i * (1 + j * .1)) % [W, H]; cv2.circle(im, tuple(int(x) for x in q), 9 + j, (40, 40, 230) if j == 0 else (230, 230, 230), -1)
        vw.write(cv2.GaussianBlur(im, (0, 0), 2.5))
    vw.release()
sr = 44100; t = np.arange(int(sr * 16)) / sr; y = np.zeros_like(t)
for b in np.arange(0, 16, .5):           # 120 bpm kick, quiet until 6 s, then loud with hats
    n = (t >= b) & (t < b + .25); tt = t[n] - b; y[n] += np.sin(2 * np.pi * (50 + 90 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12) * (.25 if b < 6 else .9)
    if b >= 6:
        m = (t >= b + .25) & (t < b + .3); y[m] += rng.normal(0, .25, m.sum())
y += .05 * np.sin(2 * np.pi * 110 * t)
song = os.path.join(d, 'song.wav'); w = wave.open(song, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
w.writeframes((np.clip(y, -1, 1) * 30000).astype(np.int16).tobytes()); w.close()

bm = audio.beats(song); print('bpm', bm['bpm'], 'drop', bm['drop'])
assert 110 < bm['bpm'] < 130, bm['bpm']
assert 5 < bm['drop'] < 7, bm['drop']
out = os.path.join(d, 'edit.mp4')
r = subprocess.run([sys.executable, '-m', 'flowcut', 'auto', clips, song, '-o', out, '--len', '8', '--scale', '.25', '--work', d], cwd=ROOT)
assert r.returncode == 0 and os.path.exists(out), 'auto failed'
print('OK', out)
