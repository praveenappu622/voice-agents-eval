import json
import os
import io
import logging
from gtts import gTTS
from pydub import AudioSegment

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPWIDTH = 2  # 16-bit PCM

def generate_audio_files(usecase_file: str, output_dir: str = "audio_assets"):
    """
    Reads a usecase JSON file, generates audio files for each 'play_audio' step
    using gTTS, saves them to output_dir, and updates the JSON with the local file paths.
    """
    if not os.path.exists(usecase_file):
        logger.error(f"Usecase file not found: {usecase_file}")
        return

    logger.info(f"Processing {usecase_file}...")
    
    with open(usecase_file, 'r') as f:
        scenarios = json.load(f)

    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created directory: {output_dir}")

    updated_count = 0
    
    for scenario in scenarios:
        scenario_id = scenario.get("id", "unknown")
        logger.info(f"Processing scenario: {scenario_id}")
        
        steps = scenario.get("steps", [])
        for i, step in enumerate(steps):
            if step.get("action") == "play_audio":
                transcript = step.get("transcript")
                if not transcript:
                    logger.warning(f"Step {i} in {scenario_id} has no transcript. Skipping.")
                    continue

                # Define filename
                safe_id = "".join([c for c in scenario_id if c.isalnum() or c in ('-', '_')])
                filename = f"{safe_id}_step_{i}.wav"
                file_path = os.path.join(output_dir, filename)
                
                # Check if we need to regenerate (optional: skip if exists? For now, overwrite)
                try:
                    logger.info(f"Generating audio for: '{transcript[:30]}...' -> {file_path}")
                    
                    # Generate MP3 with gTTS
                    tts = gTTS(text=transcript, lang='en')
                    mp3_fp = io.BytesIO()
                    tts.write_to_fp(mp3_fp)
                    mp3_fp.seek(0)
                    
                    # Convert to PCM 16kHz Mono using pydub
                    sound = AudioSegment.from_file(mp3_fp, format="mp3")
                    sound = sound.set_frame_rate(SAMPLE_RATE).set_channels(CHANNELS).set_sample_width(SAMPWIDTH)
                    
                    # Export as WAV
                    sound.export(file_path, format="wav")
                    
                    # Update step with local URL/path
                    # We use forward slashes for compatibility
                    abs_path = os.path.abspath(file_path).replace("\\", "/")
                    step["url"] = abs_path
                    updated_count += 1
                    
                except Exception as e:
                    logger.error(f"Failed to generate audio for step {i}: {e}")

    # Save updated JSON
    # Save to a new file or overwrite? Let's overwrite or save as _updated
    # The user request said "save a url to json", implying updating the json.
    
    with open(usecase_file, 'w') as f:
        json.dump(scenarios, f, indent=2)
    
    logger.info(f"Completed. Updated {updated_count} audio references in {usecase_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate audio assets for use cases")
    parser.add_argument("usecase_file", nargs="?", default="usecases.json", help="Path to usecase JSON file")
    parser.add_argument("--output", default="audio_assets", help="Directory to save audio files")
    
    args = parser.parse_args()
    
    generate_audio_files(args.usecase_file, args.output)
