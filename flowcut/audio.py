"""Audio side: beat map of a song and the final mix (music window, reverb tail, optional whooshes, loudness)."""
import os, json, shutil, subprocess, sys, numpy as np
from scipy.signal import lfilter

SR = 22050
FF = os.environ.get('FFMPEG') or shutil.which('ffmpeg')


def need_ff():
    if not FF:
        sys.exit('ffmpeg not found: install it or set FFMPEG=/path/to/ffmpeg')


def load(path, sr=SR, ch=1):
    need_ff()
    p = subprocess.run([FF, '-v', 'error', '-i', path, '-ac', str(ch), '-ar', str(sr), '-f', 'f32le', '-'], capture_output=True)
    if p.returncode:
        sys.exit('cannot read audio ' + path + '\n' + p.stderr.decode()[-400:])
    a = np.frombuffer(p.stdout, np.float32)
    return a.reshape(-1, ch) if ch > 1 else a


def _flux(x, lo, hi, hop=256, n=1024):
    win = np.hanning(n).astype(np.float32); k = (len(x) - n) // hop
    fr = np.lib.stride_tricks.as_strided(x, (k, n), (x.strides[0] * hop, x.strides[0]))
    S = np.abs(np.fft.rfft(fr * win, axis=1)); fq = np.fft.rfftfreq(n, 1 / SR); b = (fq >= lo) & (fq < hi)
    e = np.log1p(S[:, b] * 10); d = np.maximum(np.diff(e, axis=0, prepend=e[:1]), 0).sum(1)
    d -= np.convolve(d, np.ones(16) / 16, 'same'); return np.maximum(d, 0), hop / SR


def beats(path):
    """Kicks, a beat grid, tempo and the drop of a song. Times in seconds."""
    x = load(path); dur = len(x) / SR
    if dur < 2 or np.sqrt((x ** 2).mean()) < 1e-4:
        sys.exit('music is missing or silent: ' + path)
    on, dt = _flux(x, 30, 8000); lo, _ = _flux(x, 30, 160)
    # tempo: autocorrelation of the onset curve, 70-180 bpm, folded so 140 and 70 don't fight
    o = on - on.mean(); ac = np.correlate(o, o, 'full')[len(o) - 1:]; lags = np.arange(len(ac)) * dt
    ok = (lags > 60 / 180) & (lags < 60 / 70); i = np.argmax(ac * ok); per = lags[i]
    if 60 / per < 90 and ac[int(round(i / 2))] > .6 * ac[i]: per /= 2
    # phase: the grid that lands on the most onset energy
    t = np.arange(len(on)) * dt; best, ph = -1, 0
    for p in np.linspace(0, per, 48, endpoint=False):
        g = np.arange(p, dur, per); v = on[np.clip((g / dt).astype(int), 0, len(on) - 1)].sum()
        if v > best: best, ph = v, p
    grid = np.arange(ph, dur - .05, per)
    # kicks: low-band peaks above a moving threshold
    thr = np.convolve(lo, np.ones(200) / 200, 'same') * 1.8 + lo.std() * .35; kicks = []
    for j in range(2, len(lo) - 2):
        if lo[j] > thr[j] and lo[j] == lo[j - 2:j + 3].max() and (not kicks or t[j] - kicks[-1] > per * .45):
            kicks.append(round(float(t[j]), 3))
    # drop: biggest jump of 2 s loudness, low band weighted
    rms = np.sqrt(np.convolve(x ** 2, np.ones(SR // 10) / (SR // 10), 'same')[::SR // 10] + 1e-9); w = 20
    jump = [np.log(rms[k:k + w].mean() / rms[k - w:k].mean()) if w <= k < len(rms) - w else 0 for k in range(len(rms))]
    drop = float(np.argmax(jump) * .1); drop = float(grid[np.argmin(abs(grid - drop))])
    return {'file': os.path.abspath(path), 'dur': round(dur, 3), 'bpm': round(60 / per, 2), 'period': round(per, 4),
            'grid': [round(float(g), 3) for g in grid], 'kicks': kicks, 'drop': round(drop, 3)}


def window(bm, length, start=None):
    """Pick the song window: the drop sits about 35 % in and the window starts on a beat."""
    g = np.array(bm['grid'])
    if start is None:
        s = bm['drop'] - .35 * length
        s = g[np.argmin(abs(g - s))] if len(g) else max(0, s)
        start = float(min(max(0, s), max(0, bm['dur'] - length - .5)))
    return round(start, 3)


def lp(x, hz, sr):
    """One-pole low-pass along the first axis."""
    b = np.exp(-2 * np.pi * hz / sr); return lfilter([1 - b], [1, -b], x, axis=0).astype(np.float32)


def _peak(a):
    e = np.convolve(np.abs(a).mean(1) if a.ndim > 1 else np.abs(a), np.ones(480) / 480, 'same'); return int(np.argmax(e))


def mix(song, start, length, out_wav, tail=2.4, sfx=None, lufs=-14.0):
    """Music window, music fades over the last second while a reverb tail rings out (never a hard end hit).
    sfx: list of (time_s, wav_path, gain_db); each sound's loudest point lands on its time, low-passed 1.5 kHz."""
    need_ff(); R = 48000
    a = load(song, R, 2)[int(start * R):int((start + length + tail) * R)].copy()
    if len(a) < R or np.sqrt((a ** 2).mean()) < 1e-4:
        sys.exit('MUSIC MISSING OR SILENT in the window %.2f-%.2f s of %s' % (start, start + length, song))
    n = len(a); t = np.arange(n) / R; L = length
    env = np.clip((L - t) / 1.0, 0, 1) ** 1.5; env = np.minimum(env, np.clip(t / .02, 0, 1))
    dry = a * env[:, None]
    # reverb tail: a feedback comb bank on the last 1.5 s, low-passed, only after L-1.2
    src = a * ((t > L - 1.5) & (t < L))[:, None] * np.clip((t - (L - 1.5)) / .3, 0, 1)[:, None]
    wet = np.zeros_like(src)
    for d, g in ((.0297, .80), (.0371, .78), (.0411, .76), (.0437, .74), (.113, .55), (.223, .45)):
        k = int(d * R); den = np.zeros(k + 1); den[0], den[k] = 1, -g; wet += lfilter([1], den, src, axis=0) / 6
    wet = lp(wet, 3500, R)
    wet *= np.clip((t - (L - 1.2)) / .4, 0, 1)[:, None] * np.clip((L + tail - t) / tail, 0, 1)[:, None] ** 2 * .55
    y = dry + wet
    for (ts, f, gdb) in sfx or []:
        s = lp(load(f, R, 2), 1500, R)
        o = int(ts * R) - _peak(s); s = s * 10 ** (gdb / 20)
        if o < 0: s = s[-o:]; o = 0
        m = min(len(s), n - o)
        if m > 0: y[o:o + m] += s[:m]
    raw = out_wav + '.raw.wav'
    subprocess.run([FF, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(R), '-ac', '2', '-i', '-', raw], input=y.astype(np.float32).tobytes(), check=True)
    m = subprocess.run([FF, '-hide_banner', '-i', raw, '-af', 'loudnorm=I=%g:TP=-1:LRA=11:print_format=json' % lufs, '-f', 'null', '-'], capture_output=True, text=True).stderr
    j = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
    af = ('loudnorm=I=%g:TP=-1:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:offset=%s:linear=true'
          % (lufs, j['input_i'], j['input_tp'], j['input_lra'], j['input_thresh'], j['target_offset']))
    subprocess.run([FF, '-v', 'error', '-y', '-i', raw, '-af', af, '-ar', str(R), out_wav], check=True); os.remove(raw)
    return out_wav


def music_check(path, upto):
    """Bass energy per 1 s slice; returns the slices (start s) that are silent before `upto`."""
    x = load(path, 8000); n = int(upto)
    y = lp(x, 120, 8000)
    bad = []
    for k in range(n):
        s = y[k * 8000:(k + 1) * 8000]
        if not len(s) or 20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9) < -55: bad.append(k)
    return bad
