"""Footage sheet: for every clip, where its brightest light is, which way it moves, how dark it is, and its best moment."""
import os, glob, json, numpy as np, cv2

VEXT = ('.mp4', '.mov', '.m4v', '.webm', '.avi', '.mkv')
_FACE = None


def faces(g):
    """Haar face count; returns 0 when this OpenCV build has no cascades (face check is then off, see README)."""
    global _FACE
    if _FACE is None:
        try: _FACE = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
        except AttributeError: _FACE = False; print('note: this OpenCV has no face cascades, so clips are not checked for faces')
    if _FACE is False: return 0
    m = min(g.shape) // 10
    return len(_FACE.detectMultiScale(g, 1.15, 6, minSize=(max(24, m), max(24, m))))


def scan_clip(path, step=.25, maxn=80):
    c = cv2.VideoCapture(path); fps = c.get(5) or 25; n = int(c.get(7)); W, H = int(c.get(3)), int(c.get(4))
    if n < 4 or W < 16:
        return None
    dur = n / fps; k = max(1, int(round(step * fps))); idx = list(range(0, n - 2, k))[:maxn]; rows = []; nface = 0
    for i in idx:
        c.set(1, i); ok, a = c.read(); ok2, b = c.read()
        if not (ok and ok2):
            break
        sc = 192 / max(W, H); A = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); B = cv2.resize(b, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(ga, gb, None, .5, 2, 9, 2, 5, 1.1, 0); vx, vy = float(np.median(fl[..., 0])) / ga.shape[1], float(np.median(fl[..., 1])) / ga.shape[0]
        bl = cv2.GaussianBlur(ga, (0, 0), 2).astype(np.float32); thr = max(np.percentile(bl, 99.3), 60)
        ys, xs = np.nonzero(bl >= thr); sx, sy = (float(xs.mean() / ga.shape[1]), float(ys.mean() / ga.shape[0])) if len(xs) else (.5, .5)
        hsv = cv2.cvtColor(A, cv2.COLOR_BGR2HSV); red = float(((hsv[..., 0] < 8) | (hsv[..., 0] > 170)).astype(np.float32)[(hsv[..., 1] > 120) & (hsv[..., 2] > 90)].sum() / ga.size)
        if len(rows) % 4 == 0:
            g2 = cv2.cvtColor(cv2.resize(a, None, fx=480 / max(W, H), fy=480 / max(W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); nface += faces(g2) > 0
        rows.append(dict(t=round(i / fps, 3), luma=float(np.median(ga)), hi=float((ga > 200).mean()), spot=[round(sx, 3), round(sy, 3)],
                         spread=float(np.std(xs) / ga.shape[1]) if len(xs) else 0., v=[round(vx * fps, 4), round(vy * fps, 4)], red=round(red, 4)))
    c.release()
    if not rows:
        return None
    for r in rows:   # a flow-edit moment: dark with a few strong lights, steady movement
        dark = 1 - min(1, abs(r['luma'] - 35) / 60); lights = min(1, r['hi'] / .01) * (1 - min(1, max(0, r['hi'] - .12) / .2))
        mv = min(1, np.hypot(*r['v']) / .25); r['score'] = round(.45 * dark + .35 * lights + .2 * mv, 3)
    srt = sorted(rows, key=lambda r: -r['score']); best = srt[0]
    alt = next((r for r in srt[1:] if abs(r['t'] - best['t']) > 1.2), best)
    med = float(np.median([r['luma'] for r in rows]))
    return dict(file=os.path.basename(path), dur=round(dur, 2), fps=round(fps, 3), size=[W, H], luma=med, bright=med > 110,
                faces=nface, best=best, alt=alt, score=best['score'], red=float(np.mean([r['red'] for r in rows])),
                moving=float(np.median([np.hypot(*r['v']) for r in rows])))


def scan(folder, cache=None, log=print):
    files = sorted(f for f in glob.glob(os.path.join(folder, '*')) if f.lower().endswith(VEXT))
    old = {}
    if cache and os.path.exists(cache):
        old = {c['file']: c for c in json.load(open(cache))['clips']}
    out = []
    for f in files:
        b = os.path.basename(f)
        if b in old and old[b].get('mtime') == os.path.getmtime(f):
            out.append(old[b]); continue
        r = scan_clip(f)
        if r:
            r['mtime'] = os.path.getmtime(f); out.append(r); log('scan %-40s luma %3d  score %.2f%s' % (b[:40], r['luma'], r['score'], '  FACES' if r['faces'] else ''))
        else:
            log('skip ' + b + ' (unreadable)')
    res = {'folder': os.path.abspath(folder), 'clips': out}
    if cache:
        json.dump(res, open(cache, 'w'), indent=1)
    return res
