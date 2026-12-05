"""Narration with ElevenLabs: one clip per line of script/narration.txt -> tmp/vo/NN_slug.wav.
Key: ELEVENLABS_API_KEY in the environment. Voice: Brian (premade, American narration)."""
import os, re, subprocess, sys, requests
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
VOICE = os.environ.get("VOICE_ID", "nPczCjzI2devNBz1zQrb")
KEY = os.environ["ELEVENLABS_API_KEY"]
lines = [l.strip() for l in open(ROOT / "script" / "narration.txt") if l.strip()]
only = {int(x) for x in sys.argv[1:]}
out = ROOT / "tmp" / "vo"; out.mkdir(parents=True, exist_ok=True)
for i, line in enumerate(lines):
    if only and i not in only: continue
    slug = re.sub(r"[^a-z0-9]+", "_", line.lower())[:40].strip("_")
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
        headers={"xi-api-key": KEY, "Content-Type": "application/json"},
        json={"text": line, "model_id": "eleven_multilingual_v2",
              "previous_text": lines[i - 1] if i else None, "next_text": lines[i + 1] if i + 1 < len(lines) else None,
              "voice_settings": {"stability": 0.55, "similarity_boost": 0.75, "style": 0.15, "use_speaker_boost": True}}, timeout=180)
    if r.status_code != 200: sys.exit(f"line {i}: HTTP {r.status_code} {r.text[:300]}")
    mp3 = out / f"{i:02d}_{slug}.mp3"; mp3.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse", "-ar", "48000", "-ac", "1", str(mp3.with_suffix(".wav"))], check=True)
    mp3.unlink(); print(i, mp3.with_suffix(".wav").name, flush=True)
