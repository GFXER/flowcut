# flowcut

Flow edits (the furys / IZXA kind of night, car and music edit) from a folder of clips and a song. No After Effects: Python, OpenCV and ffmpeg.

```sh
python -m flowcut auto clips/ song.mp3 -o edit.mp4 --len 18 --scale .5
```

That one command:

1. scans every clip: where its brightest light sits, which way it moves, how dark it is, its best moment, and whether a face shows;
2. finds the tempo, the kicks and the drop of the song, and picks a window with the drop about a third of the way in;
3. writes a plan: cuts on the beat (slow before the drop, faster after, with a rest every few cuts), clips chained so the light the eye holds at the end of one shot is where the next one starts, and one carrier per cut (whip, light reveal, hot reveal on the drop, black hinge into it, 1-frame treatments);
4. renders the picture: speed ramps (slow middle, fast ends), motion blur, light streaks from the footage, dark grade with a red accent, flash and glow on the drop, zoom pulse on kicks;
5. mixes the sound: the music window, a fade over the last second with a reverb tail (no hard end hit), loudness at -14 LUFS / -1 dBTP;
6. checks the result (length, cuts, light, bass present in every second) and writes a 3 fps contact sheet.

The plan is plain JSON. Run the steps one by one if you want to fix it by hand between them:

```sh
python -m flowcut plan clips/ song.mp3 -o plan.json   # write the plan, then edit it
python -m flowcut check plan.json                     # flashes per second, repeats, rests, short shots
python -m flowcut render plan.json pic.mp4 --scale .5
python -m flowcut mix plan.json mix.wav --sfx whooshes/   # optional: whooshes on the whip cuts after the drop
python -m flowcut check edit.mp4
python -m flowcut sheet edit.mp4 sheet.jpg
python -m flowcut beats song.mp3
python -m flowcut scan clips/
```

The plan fields (shots, anchors, moves, treatments, flashes, glows, titles, overlays, ghosts, tracked covers) are listed at the top of `flowcut/render.py`.

## Install

```sh
git clone https://github.com/GFXER/flowcut
cd flowcut
pip install -r requirements.txt
python tests/smoke.py
```

You also need ffmpeg: the tool uses `FFMPEG` if it is set, otherwise the first `ffmpeg` on your `PATH`. The smoke test draws its own clips and song, so no footage is needed. It takes about 20 s.

## Options for `auto` and `plan`

| Option | Default | What it does |
|---|---|---|
| `--len` | 18 | length in seconds before the tail |
| `--start` | auto | song second to start at |
| `--fps` / `--size` | 24 / 1080x1920 | frame rate and frame size |
| `--accent` | red | `red` keeps red lights in colour, `none` is all grey, `all` keeps every colour |
| `--faces` | off | also use clips where a face was found |
| `--seed` | 7 | another seed gives another clip order |
| `--title` + `--font` | none | small card on black at the end |
| `--scale` | 1 | render size factor (`.5` for a fast draft) |
| `--sfx` | none | folder of whoosh files; each is low-passed at 1.5 kHz and its loudest point lands on the cut |

## What it doesn't do (yet)

- It picks clips by light, darkness and movement. It doesn't know what is in them. Look at the sheet and swap shots in the plan.
- Face detection needs an OpenCV build with Haar cascades (`opencv-python` has them). Without them it prints a note and checks nothing, so look for faces yourself.
- Beat and drop finding is tuned on electronic and rap songs. Use `--start` if the drop is wrong.
- No lyrics or typed words. The `titles` field draws text you give it.
- Before the drop it adds no sound effects, and it never adds risers or end hits.

Fast flashes can harm people with photosensitive epilepsy. `check` warns when a second has more than 3.

Made by cheats1337. MIT licence. Method and numbers come from [flow-editing](https://github.com/GFXER/flow-editing).
