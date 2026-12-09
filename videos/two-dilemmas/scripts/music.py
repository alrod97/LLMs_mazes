"""Local music beds with MusicGen (free, runs on this Mac). Writes tmp/music/<name>.wav (~28 s seeds)."""
import sys, torch, numpy as np, soundfile as sf
from transformers import AutoProcessor, MusicgenForConditionalGeneration
OUT = sys.argv[1]
BEDS = {
    "curious": "playful curious lo-fi electronic beat for a YouTube science explainer, plucky synth, soft kick and snare, warm bass, 100 bpm, no vocals",
    "tense": "tense suspenseful minimal electronic underscore, low pulsing bass, ticking percussion, dark synth pad, 90 bpm, no vocals, documentary",
}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
proc = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to(dev)
sr = model.config.audio_encoder.sampling_rate
for name, prompt in BEDS.items():
    torch.manual_seed(7)
    inp = proc(text=[prompt], padding=True, return_tensors="pt").to(dev)
    audio = model.generate(**inp, do_sample=True, guidance_scale=3.0, max_new_tokens=1400)  # ~28 s
    sf.write(f"{OUT}/{name}.wav", audio[0, 0].float().cpu().numpy(), sr)
    print(name, "done", flush=True)
