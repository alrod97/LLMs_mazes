"""YouTube cut narration: ElevenLabs v4 with audio tags, young American voice (Liam by default).

  ELEVENLABS_API_KEY=... python3 scripts/tts_yt.py [line numbers to redo]

script/yt.txt holds one line per row as `scene|text with [tags]`. Writes tmp/yt_long/NN_<slug>.wav.
"""
import os, re, subprocess, sys, requests
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VOICE = os.environ.get("VOICE_ID", "TX3LPaxmHKxFdv7VOQHJ")
MODEL = os.environ.get("TTS_MODEL", "eleven_v4")
KEY = os.environ["ELEVENLABS_API_KEY"]
rows = [l.rstrip("\n").split("|", 1) for l in open(HERE / "script" / "yt.txt") if l.strip()]

def speakable(s):
    s = re.sub(r"\bGPT-", "GPT ", s)
    return re.sub(r"(\d)\.(\d)", r"\1 point \2", s)

only = {int(x) for x in sys.argv[1:]}
out = HERE / "tmp" / os.environ.get("YT_OUT", "yt_long"); out.mkdir(parents=True, exist_ok=True)
for i, (_, text) in enumerate(rows):
    if only and i not in only: continue
    plain = re.sub(r"\[[^\]]*\]\s*", "", text)
    slug = re.sub(r"[^a-z0-9]+", "_", plain.lower())[:40].strip("_")
    for old in out.glob(f"{i:02d}_*"): old.unlink()
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
        headers={"xi-api-key": KEY, "Content-Type": "application/json"},
        json={"text": speakable(text), "model_id": MODEL, "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}}, timeout=240)
    if r.status_code != 200: sys.exit(f"line {i}: HTTP {r.status_code} {r.text[:300]}")
    mp3 = out / f"{i:02d}_{slug}.mp3"; mp3.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), "-af",
                    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                    "-ar", "48000", "-ac", "1", str(mp3.with_suffix(".wav"))], check=True)
    mp3.unlink()
    print(i, plain[:70], flush=True)
