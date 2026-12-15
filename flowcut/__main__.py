"""flowcut: flow edits from a folder of clips and a song, no After Effects.

  python -m flowcut auto CLIPS SONG -o edit.mp4 [--len 18] [--scale .5]   everything in one go
  python -m flowcut beats SONG                     tempo, kicks and the drop
  python -m flowcut scan CLIPS                     footage sheet (light, motion, best moment, faces)
  python -m flowcut plan CLIPS SONG -o plan.json   write the plan only (edit it by hand, then render)
  python -m flowcut render plan.json pic.mp4       picture only
  python -m flowcut mix plan.json mix.wav          music window + reverb tail (+ --sfx DIR)
  python -m flowcut check edit.mp4 | plan.json     checks
  python -m flowcut sheet edit.mp4 sheet.jpg       3 fps contact sheet
"""
import os, sys, json, glob, argparse, subprocess
from . import audio, scan as scn, auto, check

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def say(rows):
    bad = 0
    for lv, who, msg in rows:
        print('%-5s %-8s %s' % (lv, who, msg)); bad += lv == 'FAIL'
    return bad


def run_render(planf, out, scale=1.0, frames=None):
    cmd = [sys.executable, '-m', 'flowcut.render', planf, out, '--scale', str(scale)] + (['--frames', frames] if frames else [])
    env = dict(os.environ, PYTHONPATH=PKG + os.pathsep + os.environ.get('PYTHONPATH', ''))
    if audio.FF: env.setdefault('FFMPEG', audio.FF)
    r = subprocess.run(cmd, env=env)
    if r.returncode: sys.exit('render failed')


def sfx_cues(p, folder, gain=-16.0):
    files = sorted(f for f in glob.glob(os.path.join(folder, '*')) if f.lower().endswith(('.wav', '.aif', '.aiff', '.flac', '.mp3')))
    if not files: sys.exit('no sound files in ' + folder)
    fps, drop = p['fps'], p['song']['drop']; cues = []
    for k, s in enumerate(q for q in p['shots'] if q.get('carrier') == 'whip' and q['f'] >= drop):
        cues.append((s['f'] / fps, files[k % len(files)], gain))   # loudest point on the cut (the middle of the whip)
    return cues


def do_mix(p, out, sfx=None):
    s = p['song']; cues = sfx_cues(p, sfx) if sfx else None
    return audio.mix(s['file'], s['start'], s['length'], out, tail=s['tail'], sfx=cues)


def make_plan(a):
    work = a.work or os.path.dirname(os.path.abspath(a.out or 'x')); os.makedirs(work, exist_ok=True)
    sc = scn.scan(a.clips, os.path.join(work, 'scan.json')); bm = audio.beats(a.song)
    json.dump(bm, open(os.path.join(work, 'beats.json'), 'w'), indent=1)
    s0 = audio.window(bm, a.len, a.start); W, H = map(int, a.size.lower().split('x'))
    if a.title and not a.font: sys.exit('--title needs --font path/to/font.ttf')
    p = auto.plan(sc, bm, s0, a.len, a.fps, (W, H), a.accent, faces=a.faces, seed=a.seed, title=a.title, font=a.font)
    print('song %.1f bpm, window %.2f-%.2f s, drop at frame %d, %d shots' % (bm['bpm'], s0, s0 + a.len, p['song']['drop'], len(p['shots'])))
    return p, work


def main():
    ap = argparse.ArgumentParser(prog='flowcut', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    def planopts(q):
        q.add_argument('clips'); q.add_argument('song'); q.add_argument('-o', '--out', required=True)
        q.add_argument('--len', type=float, default=18); q.add_argument('--start', type=float, help='song second to start at (default: drop about 35%% in)')
        q.add_argument('--fps', type=int, default=24); q.add_argument('--size', default='1080x1920'); q.add_argument('--accent', default='red', choices=['red', 'none', 'all'])
        q.add_argument('--faces', action='store_true', help='also use clips where faces were found'); q.add_argument('--seed', type=int, default=7)
        q.add_argument('--title', help='small end card text'); q.add_argument('--font'); q.add_argument('--work', help='folder for plan, scan and parts')
    q = sub.add_parser('auto'); planopts(q); q.add_argument('--scale', type=float, default=1.0); q.add_argument('--sfx', help='folder of whooshes for the whip cuts after the drop')
    q = sub.add_parser('plan'); planopts(q)
    q = sub.add_parser('beats'); q.add_argument('song'); q.add_argument('-o')
    q = sub.add_parser('scan'); q.add_argument('clips'); q.add_argument('-o')
    q = sub.add_parser('render'); q.add_argument('plan'); q.add_argument('out'); q.add_argument('--scale', type=float, default=1.0); q.add_argument('--frames')
    q = sub.add_parser('mix'); q.add_argument('plan'); q.add_argument('out'); q.add_argument('--sfx')
    q = sub.add_parser('check'); q.add_argument('file')
    q = sub.add_parser('sheet'); q.add_argument('video'); q.add_argument('out')
    a = ap.parse_args()

    if a.cmd == 'beats':
        bm = audio.beats(a.song); txt = json.dumps(bm, indent=1)
        open(a.o, 'w').write(txt) if a.o else print('%.1f bpm, %d kicks, drop %.2f s' % (bm['bpm'], len(bm['kicks']), bm['drop']))
    elif a.cmd == 'scan':
        scn.scan(a.clips, a.o)
    elif a.cmd == 'plan':
        p, _ = make_plan(a); json.dump(p, open(a.out, 'w'), indent=1); say(check.check_plan(p))
    elif a.cmd == 'render':
        run_render(a.plan, a.out, a.scale, a.frames)
    elif a.cmd == 'mix':
        do_mix(json.load(open(a.plan)), a.out, a.sfx); print('wrote', a.out)
    elif a.cmd == 'check':
        if a.file.endswith('.json'): sys.exit(say(check.check_plan(json.load(open(a.file)))) > 0)
        sys.exit(say(check.check_render(a.file)) > 0)
    elif a.cmd == 'sheet':
        print(check.sheet(a.video, a.out))
    elif a.cmd == 'auto':
        p, work = make_plan(a); base = os.path.splitext(os.path.basename(a.out))[0]
        planf = os.path.join(work, base + '_plan.json'); json.dump(p, open(planf, 'w'), indent=1)
        if say(check.check_plan(p)): sys.exit('plan failed its checks: ' + planf)
        pic = os.path.join(work, base + '_pic.mp4'); wav = os.path.join(work, base + '_mix.wav')
        run_render(planf, pic, a.scale); do_mix(p, wav, a.sfx)
        subprocess.run([audio.FF, '-v', 'error', '-y', '-i', pic, '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', a.out], check=True)
        print('wrote', a.out)
        bad = say(check.check_render(a.out, p['song']['length'] - 1.2))
        print('sheet', check.sheet(a.out, os.path.join(work, base + '_sheet.jpg')))
        sys.exit(bad > 0)


if __name__ == '__main__':
    main()
