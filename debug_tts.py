from gtts import gTTS
from pydub import AudioSegment
import io
import numpy as np

def analyze(name, data):
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    rms = np.sqrt(np.mean(samples**2))
    max_val = np.max(np.abs(samples)) if len(samples) > 0 else 0
    print(f"{name}: Size={len(data)}, RMS={rms:.2f}, Max={max_val}")

text = "Hello testing 1 2 3"
print("Generating TTS...")
tts = gTTS(text=text, lang='en')
mp3_fp = io.BytesIO()
tts.write_to_fp(mp3_fp)
mp3_fp.seek(0)

print(f"MP3 size: {len(mp3_fp.getvalue())}")

print("Converting to WAV...")
sound = AudioSegment.from_file(mp3_fp, format="mp3")
sound = sound.set_frame_rate(16000).set_channels(1).set_sample_width(2)

print(f"Duration: {len(sound)} ms")
wav_data = sound.raw_data
analyze("WAV", wav_data)

# Save for manual inspection if needed (not possible here, but good for completeness)
sound.export("debug_test.wav", format="wav")
