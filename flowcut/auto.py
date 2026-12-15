"""Auto plan: cut grid from the song, a chain of clips where the eye's light stays in place, one carrier per cut."""
import math, random, re, numpy as np

TREATS = ['negative', 'slit', 'threshold', 'rgb', 'edge', 'duotone', 'crush', 'pop']
FLASHY = {'negative', 'threshold', 'pop', 'black'}


def cut_grid(bm, s0, L, fps, drop_f):
    per = bm['period']; g = [x for x in bm['grid'] if s0 <= x < s0 + L]
    fr = lambda t: int(math.ceil((t - s0) * fps - 1e-6))   # first frame at or after the sound
    pre_n = max(2, round(1.1 / per)); post = [1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2]
    if per < .38: post = [2 * k for k in post]
    cuts, i, k = [0], 0, 0
    while i < len(g):
        f = fr(g[i])
        if f > 0 and f - cuts[-1] >= 6 and f < L * fps - fps * .9:
            if not cuts or f != cuts[-1]: cuts.append(f)
        if f < drop_f:
            nxt = i + pre_n
            j = next((j for j in range(i + 1, min(nxt + 1, len(g))) if fr(g[j]) >= drop_f), None)
            i = j if j is not None else nxt
        else:
            i += post[k % len(post)]; k += 1
    if drop_f not in cuts and 0 < drop_f < L * fps:
        cuts = sorted(set(c for c in cuts if abs(c - drop_f) >= 6) | {drop_f})
    return cuts


def group(name):
    return re.sub(r'[_\-]?\d+$', '', name.rsplit('.', 1)[0]).lower()


def plan(scan, bm, s0, L, fps=24, size=(1080, 1920), accent='red', tail=2.4, faces=False, seed=7, title=None, font=None):
    rnd = random.Random(seed)
    clips = [c for c in scan['clips'] if c['dur'] >= .8 and (faces or not c['faces'])]
    if len(clips) < 3:
        raise SystemExit('need at least 3 usable clips (found %d; clips with faces are skipped unless --faces)' % len(clips))
    drop_f = int(math.ceil((bm['drop'] - s0) * fps)) if s0 < bm['drop'] < s0 + L else int(L * fps * .35)
    cuts = cut_grid(bm, s0, L, fps, drop_f); end = int(round((L + tail) * fps)); N = len(cuts)
    # pool of moments: each clip's best moment, then its second one
    pool = [(c, c['best']) for c in clips] + [(c, c['alt']) for c in clips if abs(c['alt']['t'] - c['best']['t']) > 1.2]
    used, order, prev = set(), [], None
    di = cuts.index(drop_f) if drop_f in cuts else -1
    for n in range(N):
        cand = [p for p in pool if id(p[1]) not in used] or pool
        def val(p):
            c, m = p; v = m['score'] + rnd.random() * .08
            if prev is not None:
                pc, pm = prev
                v += .25 * (1 - min(1, abs(m['luma'] - pm['luma']) / 80))
                v -= .5 if c['file'] == pc['file'] else 0
                v += .12 if (n < di and group(c['file']) == group(pc['file'])) else 0   # chains before the drop
            if n == di: v += 2 * min(1, m['hi'] / .03)        # the drop gets the most light
            if n == 0: v += .3 * (1 - min(1, np.hypot(*m['v']) / .2))   # calm opener
            return v
        p = max(cand, key=val); used.add(id(p[1])); order.append(p); prev = p
    shots, treat, flashes, glows, shakes, at = [], [], [], [], [], [.5, .55]
    tk = rnd.randrange(len(TREATS)); last_t = None; flashy_frames = []
    for n, (c, m) in enumerate(order):
        f = cuts[n]; nf = (cuts[n + 1] if n + 1 < N else end) - f; post = f >= drop_f
        span = nf / fps * (1.4 if post else 1.0); half = min(c['dur'] / 2 - .05, span / 2 + .15)
        t = min(max(m['t'], half), c['dur'] - half)
        rest = nf >= fps * .62 and post
        s = dict(id='S%02d' % (n + 1), file=c['file'], f=f, t=round(t, 3), anc=m['spot'], at=[round(a, 3) for a in at],
                 z=[1.06, 1.13] if not post else [1.12, 1.2], sp=.45 if not post else (.4 if rest else .7))
        if c['bright']:
            s['gain'] = .68
        if n > 0:
            pm = order[n - 1][1]; v = np.array(pm['v']); sp_ = np.hypot(*v)
            if n == di:
                s.update(carrier='light', light='revealhot', out=2, **{'in': 6}, mv=[0, 0, 0, .14])
                flashes.append(dict(f=f, pre=2, post=6, amt=1.2)); glows.append(dict(f=f, pre=4, post=8, amt=.85)); shakes.append(dict(f=f, amp=.011, rot=.9))
            elif n == di - 1:
                s.update(carrier='light', light='hot', out=2, **{'in': 5}, mv=[0, 0, 0, .05])
            elif order[n - 1] is not None and (cuts[n] - cuts[n - 1]) >= fps * .62 and post:
                s.update(carrier='reveal', light='reveal', out=2, **{'in': 6}, mv=[0, 0, rnd.choice([-2, 2]), .06])
            elif sp_ > .03 or post:
                d = v / sp_ if sp_ > 1e-3 else np.array([rnd.choice([-1, 1]), 0.]); mag = .14 if not post else .2
                s.update(carrier='whip', out=3 if post else 4, **{'in': 5 if post else 7},
                         mv=[round(float(d[0]) * mag, 3), round(float(d[1]) * mag * .6, 3), rnd.choice([-1, 1]) * (3 if post else 1.5), .1 if post else .04])
            else:
                s.update(carrier='light', light='hot', out=2, **{'in': 5}, mv=[0, 0, 0, .04])
            if post and n != di and n % 3 == 1:          # 1-frame treatment on the outgoing frame
                tf = f - 1
                kind = TREATS[tk % len(TREATS)]; tk += 1
                if kind == last_t: kind = TREATS[tk % len(TREATS)]; tk += 1
                if kind in FLASHY:
                    flashy_frames = [x for x in flashy_frames if tf - x < fps]
                    if len(flashy_frames) >= 2: kind = 'slit'
                    else: flashy_frames.append(tf)
                treat.append(dict(f=tf, kind=kind, n=1)); last_t = kind
        shots.append(s)
        # next shot keeps the light where the eye is, drifting a little toward the middle
        at = [round(.82 * m['spot'][0] + .18 * .5, 3), round(.82 * m['spot'][1] + .18 * .52, 3)]
        at = [min(.72, max(.28, at[0])), min(.7, max(.3, at[1]))]
    if 0 < drop_f and di > 0:
        treat.append(dict(f=drop_f - 2, kind='black', n=2))   # black hinge into the drop
    Lf = int(L * fps); kicks = [round((k - s0) * fps, 1) for k in bm['kicks'] if drop_f <= (k - s0) * fps < Lf]
    p = dict(fps=fps, size=list(size), end=end, clips=scan['folder'], accent=accent, look='furys-chain', kicks=kicks, kick_amt=.03,
             shots=shots, treat=sorted(treat, key=lambda q: q['f']), flashes=flashes, glows=glows, shakes=shakes,
             end_fade=[Lf - fps, fps], fade_all=True, song=dict(file=bm['file'], start=s0, length=L, tail=tail, drop=drop_f))
    if title:
        p['titles'] = [dict(a=Lf + 4, b=end - 6, text=title, y=.47, px=90, font=font or '', **{'in': 8, 'out': 10})]
        p['end_fade'] = [Lf - fps, fps]; p['fade_all'] = False
    return p
