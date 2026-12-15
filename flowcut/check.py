"""Checks: the plan before rendering, the render after (length, music present, cuts, holds), and a 3 fps contact sheet."""
import os, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from . import audio

FLASHY = {'negative', 'threshold', 'pop', 'black', 'crush'}


def check_plan(p):
    out = []; S = sorted(p['shots'], key=lambda s: s['f']); fps = p['fps']
    ends = [s['f'] for s in S[1:]] + [p['end']]; L = [e - s['f'] for s, e in zip(S, ends)]
    for s, n in zip(S, L):
        if n < 5: out.append(('FAIL', s['id'], 'shot is %d f, under 5' % n))
    for a, b in zip(S, S[1:]):
        if b.get('carrier') and b.get('carrier') == a.get('carrier') == 'light' and b.get('light') == a.get('light') == 'revealhot':
            out.append(('WARN', b['id'], 'two hot reveals in a row'))
    T = sorted(p.get('treat', []), key=lambda q: q['f'])
    for a, b in zip(T, T[1:]):
        if a['kind'] == b['kind'] and b['f'] - a['f'] < fps * 2: out.append(('WARN', 'f%d' % b['f'], 'same treatment twice in 2 s: ' + a['kind']))
    fl = sorted([q['f'] + k for q in T if q['kind'] in FLASHY for k in range(q.get('n', 1))] + [q['f'] for q in p.get('flashes', [])])
    for i, f in enumerate(fl):
        if sum(1 for g in fl[i:] if g - f < fps) > 3: out.append(('WARN', 'f%d' % f, 'more than 3 flashes in a second (photosensitive risk)')); break
    busy = [n for n in L[:-1]]
    if busy and max(busy) < fps * .6: out.append(('WARN', '-', 'no rest: no shot of 15+ frames between the busy cuts'))
    return out


def probe(path):
    c = cv2.VideoCapture(path); fps, n = c.get(5), int(c.get(7)); c.release(); return fps, n


def cuts_of(path, step=1):
    c = cv2.VideoCapture(path); prev = pg = None; d = []; lum = []; gd = []
    while True:
        ok, im = c.read()
        if not ok: break
        sm = cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA); h = cv2.calcHist([sm], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel(); h /= h.sum() + 1e-9
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32); gd.append(0 if pg is None else float(np.abs(g - pg).mean())); pg = g
        d.append(0 if prev is None else .5 * np.abs(h - prev).sum()); prev = h; lum.append(float(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).mean()))
    c.release(); d = np.array(d) + np.array(gd) / 40
    cut = [i for i in range(2, len(d) - 2) if d[i] > .3 and d[i] == d[i - 2:i + 3].max()]
    return cut, np.array(lum)


def check_render(path, music_until=None):
    fps, n = probe(path); out = [('INFO', 'length', '%.2f s, %d frames at %g fps' % (n / fps, n, fps))]
    cut, lum = cuts_of(path)
    if cut:
        holds = np.diff([0] + cut + [n]); out.append(('INFO', 'cuts', '%d cuts, %.1f per second, longest hold %.2f s' % (len(cut), len(cut) / (n / fps), holds.max() / fps)))
    out.append(('INFO', 'light', 'median luma %d/255 (flow edits sit around 10-45)' % np.median(lum)))
    has_a = subprocess.run([audio.FF, '-v', 'error', '-i', path, '-map', '0:a:0', '-t', '0.1', '-f', 'null', '-'], capture_output=True).returncode == 0
    if not has_a:
        out.append(('FAIL', 'music', 'no audio stream'))
    else:
        bad = audio.music_check(path, music_until or n / fps - 2)
        out.append(('FAIL', 'music', 'silent bass in seconds %s' % bad[:12]) if bad else ('PASS', 'music', 'bass present in every second'))
    return out


def sheet(path, out, per_s=3, cols=8, tw=220):
    fps, n = probe(path); c = cv2.VideoCapture(path); step = max(1, int(round(fps / per_s))); tiles = []
    for i in range(0, n, step):
        c.set(1, i); ok, im = c.read()
        if not ok: break
        h = int(im.shape[0] * tw / im.shape[1]); t = Image.fromarray(cv2.cvtColor(cv2.resize(im, (tw, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(t); d.rectangle((0, 0, 92, 16), fill=(0, 0, 0)); d.text((3, 2), '%5.2fs f%d' % (i / fps, i), fill=(255, 255, 255), font=ImageFont.load_default()); tiles.append(t)
    c.release()
    if not tiles: return None
    th = tiles[0].height; rows = (len(tiles) + cols - 1) // cols; S = Image.new('RGB', (cols * tw, rows * th), (20, 20, 20))
    for k, t in enumerate(tiles): S.paste(t, ((k % cols) * tw, (k // cols) * th))
    S.save(out, quality=88); return out
