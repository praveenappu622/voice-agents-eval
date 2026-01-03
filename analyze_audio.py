import os
import numpy as np
from pydub import AudioSegment

file_path = "audio_assets/dental_001_happy_path_step_0.wav"

if os.path.exists(file_path):
    print(f"Analyzing {file_path}")
    sound = AudioSegment.from_file(file_path)
    print(f"Channels: {sound.channels}, Frame Rate: {sound.frame_rate}, Sample Width: {sound.sample_width}")
    
    samples = np.array(sound.get_array_of_samples())
    if len(samples) == 0:
        print("No samples found.")
    else:
        # Cast to float64 to avoid overflow
        samples_f = samples.astype(np.float64)
        rms = np.sqrt(np.mean(samples_f**2))
        max_val = np.max(np.abs(samples))
        print(f"RMS: {rms:.2f}")
        print(f"Max Amplitude: {max_val}")
        print(f"First 10 samples: {samples[:10]}")
else:
    print("File not found.")
