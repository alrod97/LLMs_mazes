"""Narration with ElevenLabs (Brian by default) for both films.

  ELEVENLABS_API_KEY=... python3 scripts/tts_elevenlabs.py long|short [line numbers to redo]

Writes tmp/el_<film>/<name>.wav, one per line, named like the clips build.py expects (NN_, 04b_, 29a_ ...).
Run build.py with VO_DIR=tmp/el_<film>.
"""
import os, re, subprocess, sys, requests
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
FILM = sys.argv[1]
VOICE = os.environ.get("VOICE_ID", "nPczCjzI2devNBz1zQrb")
KEY = os.environ["ELEVENLABS_API_KEY"]
rd = lambda f: [l.strip() for l in open(HERE / "script" / f) if l.strip()]

if FILM == "long":
    base, sp = rd("long.txt"), rd("long_spatial.txt")
    names = ["00-"] + [f"{i:02d}" for i in range(25)] + ["24a"] + [f"{i:02d}" for i in range(25, 30)] + [f"29{c}" for c in "abcdef"] + ["30"]
    lines = rd("long_hook.txt") + base[:25] + rd("long_fate.txt") + base[25:30] + sp + base[30:]
else:
    base, ex, sp = rd("short.txt"), rd("short_extra.txt"), [l for l in rd("tts_short_spatial.txt")]
    sp = [sp[0].replace("G P T five point six", "GPT-5.6")]
    names = ["00", "00b", "01", "02", "03", "04", "04b", "05", "05b", "05c", "06"]
    lines = rd("short_why.txt") + base[:5] + ex[:1] + base[5:6] + ex[1:] + sp + base[6:]
assert len(names) == len(lines), (len(names), len(lines))

def speakable(s):
    s = re.sub(r"\bGPT-", "GPT ", s)
    s = re.sub(r"(\d)\.(\d)", r"\1 point \2", s)
    return s

only = {x for x in sys.argv[2:]}
out = HERE / "tmp" / f"el_{FILM}"; out.mkdir(parents=True, exist_ok=True)
spk = [speakable(l) for l in lines]
for i, (n, line) in enumerate(zip(names, spk)):
    if only and n not in only: continue
    slug = re.sub(r"[^a-z0-9]+", "_", line.lower())[:40].strip("_")
    for old in out.glob(f"{n}_*"): old.unlink()
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
        headers={"xi-api-key": KEY, "Content-Type": "application/json"},
        json={"text": line, "model_id": "eleven_multilingual_v2",
              "previous_text": spk[i - 1] if i else None, "next_text": spk[i + 1] if i + 1 < len(spk) else None,
              "voice_settings": {"stability": 0.55, "similarity_boost": 0.75, "style": 0.15, "use_speaker_boost": True}}, timeout=180)
    if r.status_code != 200: sys.exit(f"line {n}: HTTP {r.status_code} {r.text[:300]}")
    mp3 = out / f"{n}_{slug}.mp3"; mp3.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), "-af",
                    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                    "-ar", "48000", "-ac", "1", str(mp3.with_suffix(".wav"))], check=True)
    mp3.unlink()
    print(n, line[:70], flush=True)
