import asyncio
import json
import os
import wave
import time
from datetime import datetime
import logging
import queue
import threading
from typing import List, Dict, Any,Optional
from elevanLabs import ElevenLabsClient
import numpy as np
import io
from gtts import gTTS
from pydub import AudioSegment

try:
    from pydub.playback import play as pydub_play
    CAN_PLAY_AUDIO = True
except ImportError:
    CAN_PLAY_AUDIO = False

try:
    import winsound
    CAN_WINSOUND = True
except ImportError:
    CAN_WINSOUND = False

# Mock imports for audio generation if real files are missing
import random
import struct

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
SAMPLE_RATE = 16000
CHANNELS = 1
sampwidth = 2 # 16-bit PCM

class AudioPlayer:
    def __init__(self):
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def play(self, audio_bytes: bytes, wav_header_func):
        if not audio_bytes:
            return
        self.queue.put((audio_bytes, wav_header_func))

    def stop(self):
        self.stop_event.set()
        self.queue.put(None) # Sentinel
        self.thread.join()

    def _worker(self):
        while not self.stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.5)
                if item is None:
                    break
                
                audio_bytes, wav_header_func = item
                logger.info(f"Playback worker: playing {len(audio_bytes)} bytes")
                
                if CAN_WINSOUND:
                    try:
                        wav_data = wav_header_func(audio_bytes)
                        winsound.PlaySound(wav_data, winsound.SND_MEMORY)
                    except Exception as e:
                        logger.error(f"Winsound playback error: {e}")
                elif CAN_PLAY_AUDIO:
                    try:
                        segment = AudioSegment(
                            data=audio_bytes,
                            sample_width=sampwidth,
                            frame_rate=SAMPLE_RATE,
                            channels=CHANNELS
                        )
                        pydub_play(segment)
                    except Exception as e:
                        logger.error(f"Pydub playback error: {e}")
                
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Playback worker error: {e}")

class TestRunner:
    def __init__(self, agent_id: str, audible: bool = False):
        self.agent_id = agent_id
        self.audible = audible
        self.results = []
        self.audio_player = None
        
        if self.audible:
            if not CAN_PLAY_AUDIO and not CAN_WINSOUND:
                logger.warning("Audible output requested but no playback method available. Output will be silent.")
            else:
                logger.info(f"Initializing AudioPlayer (Winsound: {CAN_WINSOUND}, Pydub: {CAN_PLAY_AUDIO})")
                self.audio_player = AudioPlayer()

    async def run_suite(self, usecase_file: str):
        logger.info(f"Loading use cases from {usecase_file}")
        with open(usecase_file, 'r') as f:
            scenarios = json.load(f)

        for scenario in scenarios:
            logger.info(f"Running scenario: {scenario['scenario_name']} ({scenario['id']})")
            result = await self.run_scenario(scenario)
            self.results.append(result)
            logger.info(f"Scenario finished. Result: {result['status']}")

        self.generate_report()
        if self.audio_player:
            self.audio_player.stop()

    def _create_wav_in_memory(self, pcm_data: bytes) -> bytes:
        import struct
        
        byte_rate = SAMPLE_RATE * CHANNELS * sampwidth
        block_align = CHANNELS * sampwidth
        
        header = b'RIFF'
        header += struct.pack('<I', 36 + len(pcm_data)) 
        header += b'WAVE'
        header += b'fmt '
        header += struct.pack('<I', 16) 
        header += struct.pack('<H', 1) 
        header += struct.pack('<H', CHANNELS)
        header += struct.pack('<I', SAMPLE_RATE)
        header += struct.pack('<I', byte_rate)
        header += struct.pack('<H', block_align)
        header += struct.pack('<H', sampwidth * 8) 
        header += b'data'
        header += struct.pack('<I', len(pcm_data))
        
        return header + pcm_data

    def _calculate_rms(self, audio_bytes: bytes) -> float:
        """Calculate RMS amplitude of audio bytes (16-bit PCM)."""
        if not audio_bytes:
            return 0.0
        try:
            # Convert bytes to numpy array of int16
            samples = np.frombuffer(audio_bytes, dtype=np.int16)
            if len(samples) == 0:
                return 0.0
            # Cast to float64 to avoid overflow during squaring
            return np.sqrt(np.mean(samples.astype(np.float64)**2))
        except Exception as e:
            logger.error(f"Error calculating RMS: {e}")
            return 0.0

    def _play_audio_data(self, audio_bytes: bytes):
        if self.audio_player:
            rms = self._calculate_rms(audio_bytes)
            logger.info(f"Queuing audio for playback: {len(audio_bytes)} bytes, RMS: {rms:.2f}")
            if rms < 100:
                logger.warning("Audio appears to be silent or near-silent.")
            
            self.audio_player.play(audio_bytes, self._create_wav_in_memory)

    def _get_noise_segment(self, noise_type: str) -> Optional[AudioSegment]:
        noise_map = {
            "market": "audio_assets/static_sounds/market_multi_background.mp3",
            "traffic": "audio_assets/static_sounds/traffic.mp3",
            "train": "audio_assets/static_sounds/train_sound.mp3",
            "construction": "audio_assets/static_sounds/traffic.mp3", # Fallback
            "office": "audio_assets/static_sounds/market_multi_background.mp3" # Fallback
        }
        
        noise_file = None
        for key, path in noise_map.items():
            if key in noise_type.lower():
                noise_file = path
                break
        
        if not noise_file or not os.path.exists(noise_file):
            logger.warning(f"Background noise file not found for type: {noise_type}")
            return None
            
        try:
            segment = AudioSegment.from_file(noise_file)
            return segment.set_frame_rate(SAMPLE_RATE).set_channels(CHANNELS).set_sample_width(sampwidth)
        except Exception as e:
            logger.error(f"Error loading noise file {noise_file}: {e}")
            return None

    def mix_background_noise(self, user_audio_bytes: bytes, noise_type: str, volume: float = 0.5, noise_segment: Optional[AudioSegment] = None) -> bytes:
        """Mixes user audio with background noise."""
        try:
            user_segment = AudioSegment(
                data=user_audio_bytes,
                sample_width=sampwidth,
                frame_rate=SAMPLE_RATE,
                channels=CHANNELS
            )
            
            if not noise_segment:
                noise_segment = self._get_noise_segment(noise_type)
            
            if not noise_segment:
                return user_audio_bytes

            # Loop noise if shorter than user audio
            while len(noise_segment) < len(user_segment):
                noise_segment += noise_segment
            
            # Trim noise to match user audio duration
            noise_segment = noise_segment[:len(user_segment)]
            
            if volume <= 0:
                return user_audio_bytes
                
            gain_db = 20 * np.log10(volume)
            noise_segment = noise_segment.apply_gain(gain_db)
            
            mixed = user_segment.overlay(noise_segment)
            return mixed.raw_data
            
        except Exception as e:
            logger.error(f"Failed to mix background noise: {e}")
            return user_audio_bytes

    async def _stream_silence_or_noise(self, client, duration: float, noise_segment: Optional[AudioSegment], volume: float = 0.5):
        """Streams silence or noise for a specific duration."""
        chunk_size = 1600 # 50ms
        bytes_per_chunk = chunk_size
        chunks_needed = int((duration * SAMPLE_RATE * 2) / bytes_per_chunk)
        
        # If noise, prepare a segment of the needed length
        current_noise_bytes = b""
        if noise_segment:
            needed_ms = duration * 1000
            segment = noise_segment
            while len(segment) < needed_ms:
                segment += noise_segment
            segment = segment[:needed_ms]
            
            # Apply volume
            gain_db = 20 * np.log10(volume)
            segment = segment.apply_gain(gain_db)
            current_noise_bytes = segment.raw_data
        
        for i in range(chunks_needed):
            if noise_segment and i * bytes_per_chunk < len(current_noise_bytes):
                chunk = current_noise_bytes[i*bytes_per_chunk : (i+1)*bytes_per_chunk]
                if len(chunk) < bytes_per_chunk:
                    # Pad last chunk
                    padding = bytes(bytes_per_chunk - len(chunk))
                    chunk += padding
            else:
                chunk = bytes(bytes_per_chunk) # Silence
                
            await client.send_audio_chunk(chunk)
            await asyncio.sleep(0.05)

    async def _wait_streaming(self, client, condition_event, timeout, noise_segment: Optional[AudioSegment], volume: float = 0.5):
        """Waits for an event while streaming silence or noise."""
        if asyncio.iscoroutine(condition_event):
            logger.error("CRITICAL ERROR: _wait_streaming received a coroutine instead of an asyncio.Event! Correcting...")
            # If we received a coroutine (e.g. .wait() was called), we can't recover easily for polling.
            # But we can assume it's the wait coroutine.
            # However, we really need the Event object to poll .is_set().
            raise ValueError(f"condition_event must be an asyncio.Event, got {type(condition_event)}")

        start_wait = time.time()
        chunk_size = 1600 # 50ms
        
        # Pre-prepare a long noise buffer (e.g. 10s) to slice from
        noise_buffer = b""
        if noise_segment:
            needed_ms = 10000 
            segment = noise_segment
            while len(segment) < needed_ms:
                segment += noise_segment
            segment = segment[:needed_ms]
            gain_db = 20 * np.log10(volume)
            segment = segment.apply_gain(gain_db)
            noise_buffer = segment.raw_data

        offset = 0
        while not condition_event.is_set():
            if time.time() - start_wait > timeout:
                raise asyncio.TimeoutError
            
            if noise_segment:
                if offset + chunk_size > len(noise_buffer):
                    offset = 0
                chunk = noise_buffer[offset:offset+chunk_size]
                offset += chunk_size
            else:
                chunk = bytes(chunk_size)
            
            await client.send_audio_chunk(chunk)
            await asyncio.sleep(0.05)

    async def run_scenario(self, scenario: Dict[str, Any]) -> Dict[str, Any]:
        client = ElevenLabsClient(agent_id=self.agent_id)
        
        # Load continuous noise if specified
        continuous_noise_type = scenario.get("continuous_background_noise")
        continuous_noise_volume = scenario.get("continuous_noise_volume", 0.5)
        continuous_noise_segment = None
        
        if continuous_noise_type:
            logger.info(f"Scenario has continuous background noise: {continuous_noise_type}")
            continuous_noise_segment = self._get_noise_segment(continuous_noise_type)

        scenario_metrics = {
            "id": scenario["id"],
            "name": scenario["scenario_name"],
            "created_at": time.time(),
            "created_at_human": datetime.fromtimestamp(time.time()).isoformat(),
            "status": "passed",
            "logs": [],
            "metrics": {},
            "conversation_turns": [],
            "chat_history": []
        }
        
        # Container for the current active turn to be updated by callbacks
        active_turn = {"data": None}

        state = {
            "last_agent_response": "",
            "last_tool_call": {},
            "response_received": asyncio.Event(),
            "tool_call_received": asyncio.Event(),
            "first_audio_received": asyncio.Event()
        }
        
        audio_input_buffer = bytearray()
        audio_output_buffer = bytearray()

        async def on_agent_response(text):
            state["last_agent_response"] = text
            state["response_received"].set()
            scenario_metrics["logs"].append(f"Agent response: {text}")
            
            # Record in chat history
            scenario_metrics["chat_history"].append({
                "role": "ai",
                "message": text,
                "timestamp": time.time(),
                "timestamp_human": datetime.fromtimestamp(time.time()).isoformat()
            })
            
            if active_turn["data"]:
                turn = active_turn["data"]
                now = time.time()
                if turn["ai_first_received_time"] is None:
                    turn["ai_first_received_time"] = now
                    turn["ai_first_received_time_human"] = datetime.fromtimestamp(now).isoformat()
                turn["ai_last_chunk_time"] = now
                turn["ai_last_chunk_time_human"] = datetime.fromtimestamp(now).isoformat()
                turn["ai_transcript"] = text

        async def on_tool_call(tool_event):
            state["last_tool_call"] = tool_event
            state["tool_call_received"].set()
            tool_name = tool_event.get('tool_name')
            scenario_metrics["logs"].append(f"Tool call: {tool_name}")
            
            # Record in chat history
            scenario_metrics["chat_history"].append({
                "role": "tool_call",
                "message": f"Tool called: {tool_name}",
                "details": tool_event,
                "timestamp": time.time(),
                "timestamp_human": datetime.fromtimestamp(time.time()).isoformat()
            })

        async def on_turn_metrics(metrics):
            logger.info(f"Received turn metrics: {metrics}")
            # If active turn has seen AI activity, assume metrics are for it.
            # Otherwise, if active turn is new/empty of AI response, it's likely for the previous turn.
            if active_turn["data"] and active_turn["data"].get("ai_first_received_time"):
                active_turn["data"].update(metrics)
            elif scenario_metrics["conversation_turns"]:
                # Attach to the last archived turn
                scenario_metrics["conversation_turns"][-1].update(metrics)
                logger.info("Attached metrics to previous turn.")
            elif active_turn["data"]:
                active_turn["data"].update(metrics)

        async def on_audio(audio_bytes):
            audio_output_buffer.extend(audio_bytes)
            if not state["first_audio_received"].is_set():
                state["first_audio_received"].set()
            
            if active_turn["data"]:
                turn = active_turn["data"]
                now = time.time()
                if turn["ai_first_received_time"] is None:
                    turn["ai_first_received_time"] = now
                    turn["ai_first_received_time_human"] = datetime.fromtimestamp(now).isoformat()
                turn["ai_last_chunk_time"] = now
                turn["ai_last_chunk_time_human"] = datetime.fromtimestamp(now).isoformat()

            self._play_audio_data(audio_bytes)

        client.on("agent_response", on_agent_response)
        client.on("client_tool_call", on_tool_call)
        client.on("conversation_turn_metrics", on_turn_metrics)
        client.on("audio", on_audio)

        try:
            await client.connect()
            
            start_time = time.time()
            
            for step in scenario["steps"]:
                action = step["action"]
                
                if action == "play_audio":
                    # Archive previous turn if it exists
                    if active_turn["data"]:
                        turn = active_turn["data"]
                        # Calculate latencies if we have response times
                        if turn["user_sent_time"] and turn["ai_first_received_time"]:
                            turn["latency_ms"] = (turn["ai_first_received_time"] - turn["user_sent_time"]) * 1000
                        if turn["ai_first_received_time"] and turn["ai_last_chunk_time"]:
                            turn["turn_duration_ms"] = (turn["ai_last_chunk_time"] - turn["ai_first_received_time"]) * 1000
                        scenario_metrics["conversation_turns"].append(turn)
                    
                    # Start new turn
                    now = time.time()
                    transcript_text = step.get('transcript', '')
                    active_turn["data"] = {
                        "step_action": "play_audio",
                        "user_transcript": transcript_text,
                        "user_sent_time": now,
                        "user_sent_time_human": datetime.fromtimestamp(now).isoformat(),
                        "ai_first_received_time": None,
                        "ai_last_chunk_time": None,
                        "ai_transcript": ""
                    }
                    
                    # Record in chat history
                    scenario_metrics["chat_history"].append({
                        "role": "user",
                        "message": transcript_text,
                        "timestamp": now,
                        "timestamp_human": datetime.fromtimestamp(now).isoformat()
                    })

                    state["response_received"].clear()
                    state["first_audio_received"].clear()
                    state["last_agent_response"] = ""
                    
                    transcript = transcript_text
                    audio_url = step.get('url')
                    interrupt = step.get('interrupt', False)
                    background_noise = step.get('background_noise')
                    noise_volume = step.get('noise_volume', 0.5)
                    
                    logger.info(f"Action: play_audio - {transcript} (Interrupt: {interrupt}, Noise: {background_noise})")
                    
                    if audio_url and os.path.exists(audio_url):
                        logger.info(f"Loading audio from file: {audio_url}")
                        audio_data = await self.load_audio_file(audio_url)
                        logger.info(f"Loaded {len(audio_data)} bytes from file")
                    else:
                        if audio_url:
                            logger.warning(f"Audio file not found: {audio_url}")
                        audio_data = await self.generate_audio_from_text(transcript)
                        logger.info(f"Generated {len(audio_data)} bytes from text")
                    
                    # Mix background noise if specified
                    if background_noise:
                         logger.info(f"Mixing background noise: {background_noise} at volume {noise_volume}")
                         audio_data = self.mix_background_noise(audio_data, background_noise, noise_volume)

                    self._play_audio_data(audio_data)

                    chunk_size = 1600 # 50ms at 16khz (16000 * 2 bytes * 0.05)
                    logger.info(f"Streaming audio ({len(audio_data)} bytes) in {chunk_size} byte chunks...")
                    
                    for i in range(0, len(audio_data), chunk_size):
                        chunk = audio_data[i:i+chunk_size]
                        audio_input_buffer.extend(chunk)
                        await client.send_audio_chunk(chunk)
                        await asyncio.sleep(0.05) 
                    
                    logger.info("Finished streaming audio.")
                    
                    # Send silence or noise padding to ensure VAD tail is detected
                    logger.info("Sending silence/noise padding...")
                    silence_duration = 0.5 # 0.5 sec
                    await self._stream_silence_or_noise(client, silence_duration, continuous_noise_segment, continuous_noise_volume)
                        
                elif action == "wait_for_agent_speech":
                    logger.info("Action: wait_for_agent_speech")
                    try:
                        await self._wait_streaming(client, state["first_audio_received"], 10.0, continuous_noise_segment, continuous_noise_volume)
                        logger.info("Agent speech started.")
                    except asyncio.TimeoutError:
                        logger.warning("Timeout waiting for agent speech start")
                
                elif action == "play_noise":
                    logger.info(f"Action: play_noise - {step.get('type')}")
                    noise_data = self.generate_noise_audio(duration_sec=2, intensity=step.get("intensity", 0.5))
                    self._play_audio_data(noise_data)
                    # Mix with continuous noise if active
                    if continuous_noise_segment:
                        noise_data = self.mix_background_noise(noise_data, continuous_noise_type, continuous_noise_volume, continuous_noise_segment)

                    chunk_size = 1600 # 50ms
                    for i in range(0, len(noise_data), chunk_size):
                        chunk = noise_data[i:i+chunk_size]
                        audio_input_buffer.extend(chunk)
                        await client.send_audio_chunk(chunk)
                        await asyncio.sleep(0.05)

                elif action == "wait":
                    duration = step.get("duration_ms", 1000) / 1000.0
                    logger.info(f"Action: wait {duration}s")
                    await self._stream_silence_or_noise(client, duration, continuous_noise_segment, continuous_noise_volume)
                    
                elif action == "expect_response":
                    logger.info("Action: expect_response")
                    try:
                        await self._wait_streaming(client, state["response_received"], 10.0, continuous_noise_segment, continuous_noise_volume)
                        keywords = step.get("contains_keywords", [])
                        if keywords:
                            found = False
                            for kw in keywords:
                                if kw.lower() in state["last_agent_response"].lower():
                                    found = True
                                    break
                            if not found:
                                logger.warning(f"Expected keywords {keywords} not found in '{state['last_agent_response']}'")
                                scenario_metrics["status"] = "failed"
                                scenario_metrics["logs"].append(f"Assertion failed: Expected {keywords}, got '{state['last_agent_response']}'")
                        
                        state["response_received"].clear()
                        state["last_agent_response"] = ""
                        
                    except asyncio.TimeoutError:
                        logger.error("Timeout waiting for response")
                        scenario_metrics["status"] = "failed"
                        scenario_metrics["logs"].append("Timeout waiting for response")
                
                elif action == "expect_tool_call":
                    expected_tool = step.get("tool_name")
                    logger.info(f"Action: expect_tool_call - {expected_tool}")
                    try:
                        await self._wait_streaming(client, state["tool_call_received"], 10.0, continuous_noise_segment, continuous_noise_volume)
                        actual_tool = state["last_tool_call"].get("tool_name")
                        if expected_tool and expected_tool != actual_tool:
                             logger.warning(f"Expected tool {expected_tool}, got {actual_tool}")
                             scenario_metrics["status"] = "failed"
                             scenario_metrics["logs"].append(f"Assertion failed: Expected tool {expected_tool}, got {actual_tool}")
                        
                        state["tool_call_received"].clear()
                    except asyncio.TimeoutError:
                        logger.error("Timeout waiting for tool call")
                        scenario_metrics["status"] = "failed"
                        scenario_metrics["logs"].append("Timeout waiting for tool call")

            # Archive the last turn if it exists
            if active_turn["data"]:
                turn = active_turn["data"]
                # Calculate latencies if we have response times
                if turn["user_sent_time"] and turn["ai_first_received_time"]:
                    turn["latency_ms"] = (turn["ai_first_received_time"] - turn["user_sent_time"]) * 1000
                if turn["ai_first_received_time"] and turn["ai_last_chunk_time"]:
                    turn["turn_duration_ms"] = (turn["ai_last_chunk_time"] - turn["ai_first_received_time"]) * 1000
                scenario_metrics["conversation_turns"].append(turn)

            scenario_metrics["metrics"]["duration"] = time.time() - start_time
            
            os.makedirs("recordings", exist_ok=True)
            input_filename = f"recordings/{scenario['id']}_input.wav"
            output_filename = f"recordings/{scenario['id']}_output.wav"
            
            self.save_wav(input_filename, audio_input_buffer)
            self.save_wav(output_filename, audio_output_buffer)
            
            scenario_metrics["artifacts"] = {
                "input_audio": input_filename,
                "output_audio": output_filename
            }

        except Exception as e:
            logger.error(f"Scenario error: {e}")
            scenario_metrics["status"] = "error"
            scenario_metrics["logs"].append(str(e))
        finally:
            await client.disconnect()
            
        return scenario_metrics

    async def load_audio_file(self, file_path: str) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._load_audio_file_sync, file_path)

    def _load_audio_file_sync(self, file_path: str) -> bytes:
        try:
            sound = AudioSegment.from_file(file_path)
            sound = sound.set_frame_rate(SAMPLE_RATE).set_channels(CHANNELS).set_sample_width(sampwidth)
            return sound.raw_data
        except Exception as e:
            logger.error(f"Failed to load audio file {file_path}: {e}")
            return b""

    def save_wav(self, filename: str, audio_data: bytes):
        if not audio_data:
            return
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(sampwidth)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data)

    def generate_report(self):
        passed = sum(1 for r in self.results if r["status"] == "passed")
        total = len(self.results)
        logger.info("="*50)
        logger.info(f"TEST SUMMARY: {passed}/{total} Passed")
        logger.info("="*50)
        for r in self.results:
            logger.info(f"{r['id']}: {r['status']} - {r['name']}")
            if r['status'] != "passed":
                logger.info(f"  Logs: {r['logs']}")
        
        with open("test_report.json", "w") as f:
            json.dump(self.results, f, indent=2)

    async def generate_audio_from_text(self, text: str) -> bytes:
        if not text:
            logger.warning("No text provided for audio generation")
            return self._generate_silence(duration_sec=1)
            
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._generate_audio_from_text_sync, text)

    def _generate_audio_from_text_sync(self, text: str) -> bytes:
        try:
            # Generate MP3 with gTTS
            tts = gTTS(text=text, lang='en')
            mp3_fp = io.BytesIO()
            tts.write_to_fp(mp3_fp)
            mp3_fp.seek(0)
            
            # Convert to PCM 16kHz Mono using pydub
            sound = AudioSegment.from_file(mp3_fp, format="mp3")
            sound = sound.set_frame_rate(SAMPLE_RATE).set_channels(CHANNELS).set_sample_width(sampwidth)
            
            return sound.raw_data
        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            return self._generate_silence(duration_sec=2)

    def _generate_silence(self, duration_sec=1) -> bytes:
        n_samples = int(SAMPLE_RATE * duration_sec)
        audio = np.zeros(n_samples)
        return audio.astype(np.int16).tobytes()

    def generate_noise_audio(self, duration_sec=1, intensity=0.5) -> bytes:
        n_samples = int(SAMPLE_RATE * duration_sec)
        audio = np.random.normal(0, intensity, n_samples) * 32767
        return audio.astype(np.int16).tobytes()

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run voice agent tests")
    parser.add_argument("usecase_file", nargs="?", default="usecases.json", help="Path to the usecase JSON file")
    parser.add_argument("--audible", action="store_true", help="Play agent audio output through speakers")
    args = parser.parse_args()

    # Get agent ID from env or arg
    agent_id = os.getenv("ELEVENLABS_AGENT_ID", "mock")
    
    runner = TestRunner(agent_id, audible=args.audible)
    asyncio.run(runner.run_suite(args.usecase_file))
