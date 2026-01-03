import asyncio
import json
import base64
import time
import logging
import aiohttp
import numpy as np
from typing import Optional, Callable, Dict, Any
import dotenv
dotenv.load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
import os

class ElevenLabsClient:
    def __init__(self, agent_id: str, api_key: Optional[str] = None):
        self.agent_id = agent_id
        self.api_key = os.getenv("ELEVENLABS_API_KEY") or api_key
        self.ws_url = f"wss://api.elevenlabs.io/v1/convai/conversation?agent_id={agent_id}"
        self.ws = None
        self.session = None
        self.conversation_id = None
        self.input_format = "pcm_16000"
        self.output_format = "pcm_16000"
        
        # Metrics
        self.metrics = {
            "connect_time": 0,
            "latency_breakdown": [],
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "history": []
        }
        
        self.callbacks = {}

    def on(self, event_name: str, callback: Callable):
        self.callbacks[event_name] = callback

    async def connect(self):
        start_time = time.time()
        self.session = aiohttp.ClientSession()
        headers = {}
        if self.api_key:
            headers["xi-api-key"] = self.api_key
            
        try:
            self.ws = await self.session.ws_connect(self.ws_url, headers=headers, heartbeat=15.0)
            self.metrics["connect_time"] = (time.time() - start_time) * 1000
            logger.info(f"Connected to ElevenLabs agent {self.agent_id}")
            
            # Start listening loop in background
            asyncio.create_task(self.listen())
            
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            raise

    async def disconnect(self):
        if self.ws:
            await self.ws.close()
        if self.session:
            await self.session.close()
        logger.info("Disconnected")

    async def listen(self):
        try:
            logger.info("Starting listen loop")
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    await self.handle_message(data)
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket connection closed with exception {self.ws.exception()}")
                elif msg.type == aiohttp.WSMsgType.CLOSE:
                    logger.warning(f"WebSocket closed by server. Code: {msg.data}, Msg: {msg.extra}")
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    logger.warning("WebSocket connection closed")
                elif msg.type == aiohttp.WSMsgType.CLOSING:
                    logger.warning("WebSocket connection closing")
                else:
                    logger.info(f"Received non-text message: {msg.type}")
            
            logger.info(f"Listen loop ended. Close Code: {self.ws.close_code}")
        except Exception as e:
            logger.error(f"Error in listen loop: {e}", exc_info=True)
        finally:
            logger.info("Listen loop cleanup")

    async def handle_message(self, data: Dict[str, Any]):
        event_type = data.get("type")
        # print("received msgs :",data)
        
        # Log event
        self.metrics["history"].append({
            "timestamp": time.time(),
            "type": "incoming",
            "data": data
        })

        if event_type == "conversation_initiation_metadata":
            meta = data.get("conversation_initiation_metadata_event", {})
            self.conversation_id = meta.get("conversation_id")
            self.input_format = meta.get("user_input_audio_format", "pcm_16000")
            logger.info(f"Conversation started: {self.conversation_id}")
            
        elif event_type == "user_transcript":
            trans = data.get("user_transcription_event", {})
            logger.info(f"User Transcript: {trans.get('user_transcript')}")
            if "user_transcript" in self.callbacks:
                await self.callbacks["user_transcript"](trans.get("user_transcript"))

        elif event_type == "agent_response":
            resp = data.get("agent_response_event", {})
            logger.info(f"Agent Response: {resp.get('agent_response')}")
            if "agent_response" in self.callbacks:
                await self.callbacks["agent_response"](resp.get("agent_response"))

        elif event_type == "audio":
            audio_event = data.get("audio_event", {})
            # Decode audio if needed, or just track latency
            # logger.debug("Received audio chunk")
            if "audio" in self.callbacks:
                 await self.callbacks["audio"](base64.b64decode(audio_event.get("audio_base_64", "")))

        elif event_type == "client_tool_call":
            tool_event = data.get("client_tool_call_event", {})
            logger.info(f"Tool Call: {tool_event.get('tool_name')}")
            if "client_tool_call" in self.callbacks:
                await self.callbacks["client_tool_call"](tool_event)

        elif event_type == "conversation_turn_metrics":
            metrics_event = data.get("conversation_turn_metrics_event", {})
            logger.info(f"Turn Metrics: {metrics_event}")
            if "conversation_turn_metrics" in self.callbacks:
                await self.callbacks["conversation_turn_metrics"](metrics_event)

        elif event_type == "ping":
            # Auto pong
            pong = {"type": "pong", "event_id": data.get("ping_event", {}).get("event_id")}
            await self.send_json(pong)

    async def send_audio_chunk(self, audio_bytes: bytes) -> bool:
        payload = {
            "user_audio_chunk":base64.b64encode(audio_bytes).decode('utf-8')
        }
        return await self.send_json(payload)

    async def send_json(self, data: Dict[str, Any]) -> bool:
        if self.agent_id == "mock":
            self.metrics["history"].append({
                "timestamp": time.time(),
                "type": "outgoing",
                "data": data
            })
            # Simple mock response logic
            if data.get("type") == "audio":
                # Only respond occasionally to simulate chunks
                if np.random.random() > 0.9:
                    await asyncio.sleep(0.2)
                    
                    # Simulate user transcript first
                    await self.handle_message({
                        "type": "user_transcript",
                        "user_transcription_event": {
                            "user_transcript": "Simulated user input"
                        }
                    })

                    # Simulate agent response with keywords for various tests
                    # This covers: booking, math (4), weather (tool call)
                    mock_response_text = "I can help with that. For the meeting on Tuesday at 10 AM, it is confirmed. The answer is 4. checking the weather in Paris."
                    
                    # Simulate audio event (needed for wait_for_agent_speech and metrics)
                    # Send a small silence chunk or noise as mock audio
                    mock_audio_chunk = base64.b64encode(np.zeros(1600, dtype=np.int16).tobytes()).decode('utf-8')
                    await self.handle_message({
                        "type": "audio",
                        "audio_event": {
                            "audio_base_64": mock_audio_chunk,
                            "event_id": int(time.time() * 1000)
                        }
                    })

                    await self.handle_message({
                        "type": "agent_response",
                        "agent_response_event": {
                            "agent_response": mock_response_text
                        }
                    })

                    # Simulate turn metrics
                    await self.handle_message({
                        "type": "conversation_turn_metrics",
                        "conversation_turn_metrics_event": {
                            "conversation_id": "mock_conv_id",
                            "history_item_id": "mock_item_id",
                            "metrics": {
                                "input_tokens": 50,
                                "output_tokens": 30,
                                "total_tokens": 80,
                                "prompt_tokens": 50,
                                "completion_tokens": 30
                            }
                        }
                    })

                    # Randomly simulate a tool call for the tool test
                    if np.random.random() > 0.7:
                         await self.handle_message({
                            "type": "client_tool_call",
                            "client_tool_call_event": {
                                "tool_name": "get_weather",
                                "tool_call_id": "call_123",
                                "parameters": {"location": "Paris"}
                            }
                        })
            return True

        if self.ws and not self.ws.closed:
            try:
                # logger.debug(f"Sending JSON: {data.keys()}") 
                await self.ws.send_json(data)
                self.metrics["history"].append({
                    "timestamp": time.time(),
                    "type": "outgoing",
                    "data": data
                })
                return True
            except Exception as e:
                logger.error(f"Failed to send JSON: {e}")
                return False
        else:
            logger.warning("Attempted to send JSON to closed websocket")
            return False
