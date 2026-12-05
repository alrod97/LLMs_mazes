"""Lay out the film from the narration clips.

Reads tmp/vo/*.wav (one per line of script/narration.txt), writes assets/vo/narration.wav (lines joined with
gaps), and index.html with one scene per group of lines. Scene cue times are set from word timestamps in
tmp/vo/words.json when it exists (see cues below).
"""
import json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VO = ROOT / "tmp" / "vo"
GAP = 0.55          # silence between lines
LEAD = 0.8          # silence before the first line
TAIL = 3.2          # end card hold after the last line
SCENES = [("intro", [0]), ("maze", [1, 2, 3, 4]), ("prompt", [5]), ("routes", [6, 7, 8, 9, 10, 11, 12]),
          ("quote-gpt", [13]), ("quote-claude", [14]), ("outro", [15])]

wavs = sorted(VO.glob("[0-9][0-9]_*.wav"))
assert len(wavs) == 16, f"need 16 clips, have {len(wavs)}"
dur = [float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(w)])) for w in wavs]
starts, t = [], LEAD
for d in dur:
    starts.append(round(t, 3)); t += d + GAP
total = round(t - GAP + TAIL, 2)

# Joined narration track.
out = ROOT / "assets" / "vo" / "narration.wav"; out.parent.mkdir(parents=True, exist_ok=True)
parts, inputs = [], []
for i, (w, s) in enumerate(zip(wavs, starts)):
    inputs += ["-i", str(w)]
    parts.append(f"[{i}]adelay={int(s*1000)}|{int(s*1000)}[a{i}]")
filt = ";".join(parts) + ";" + "".join(f"[a{i}]" for i in range(len(wavs))) + f"amix=inputs={len(wavs)}:normalize=0,apad=whole_dur={total}[o]"
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", filt, "-map", "[o]", "-ar", "48000", "-ac", "1", str(out)], check=True)

# Scene slots: a scene starts where its first line starts (minus a little), ends where the next scene starts.
slot = []
for k, (name, lines) in enumerate(SCENES):
    s0 = 0 if k == 0 else round(starts[lines[0]] - 0.35, 3)
    slot.append([name, s0])
for k in range(len(slot)):
    slot[k].append(round((slot[k + 1][1] if k + 1 < len(slot) else total) - slot[k][1], 3))

hosts = "\n".join(
    f'      <div id="{n}" data-composition-id="{n}" data-composition-src="compositions/{n}.html" data-start="{s}" data-duration="{d}" '
    f'data-track-index="1" data-track-kind="graphics" data-width="1920" data-height="1080"></div>' for n, s, d in slot)
html = f'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1920px; height: 1080px; overflow: hidden; background: #0c1216; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{total}" data-width="1920" data-height="1080">
{hosts}
      <audio id="narration" class="clip" src="assets/vo/narration.wav" data-start="0" data-duration="{total}" data-track-index="5" data-volume="1.6"></audio>
<!--SFX-->
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
'''
(ROOT / "index.html").write_text(html)
json.dump({"starts": starts, "dur": dur, "slots": slot, "total": total}, open(ROOT / "tmp" / "layout.json", "w"), indent=1)
print(json.dumps({"total": total, "slots": slot}, indent=1))
