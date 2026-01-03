import os
import json
import argparse
import logging
from typing import List, Dict, Any

try:
    from google import genai
    from google.genai import types
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_with_gemini(api_key: str, topic: str, num_cases: int) -> List[Dict[str, Any]]:
    client = genai.Client(api_key=api_key)
    model = "gemini-3-pro-preview"

    # Define Schema matching usecases.json structure
    schema = types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            required=["id", "scenario_name", "description", "steps"],
            properties={
                "id": types.Schema(type=types.Type.STRING),
                "scenario_name": types.Schema(type=types.Type.STRING),
                "description": types.Schema(type=types.Type.STRING),
                "continuous_background_noise": types.Schema(type=types.Type.STRING, nullable=True, description="Continuous noise type: market, traffic, train, construction, office"),
                "continuous_noise_volume": types.Schema(type=types.Type.NUMBER, nullable=True),
                "steps": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(
                        type=types.Type.OBJECT,
                        required=["action"],
                        properties={
                            "action": types.Schema(
                                type=types.Type.STRING, 
                                enum=["play_audio", "play_noise", "wait", "expect_response", "wait_for_agent_speech", "expect_tool_call"]
                            ),
                            "transcript": types.Schema(type=types.Type.STRING, nullable=True),
                            "contains_keywords": types.Schema(
                                type=types.Type.ARRAY, 
                                items=types.Schema(type=types.Type.STRING), 
                                nullable=True
                            ),
                            "duration_ms": types.Schema(type=types.Type.INTEGER, nullable=True),
                            "type": types.Schema(type=types.Type.STRING, nullable=True),
                            "intensity": types.Schema(type=types.Type.NUMBER, nullable=True),
                            "interrupt": types.Schema(type=types.Type.BOOLEAN, nullable=True),
                            "tool_name": types.Schema(type=types.Type.STRING, nullable=True),
                            "background_noise": types.Schema(type=types.Type.STRING, nullable=True, description="One of: market, traffic, train, construction, office"),
                            "noise_volume": types.Schema(type=types.Type.NUMBER, nullable=True)
                        }
                    )
                )
            }
        )
    )
    
    prompt = f"""
    Generate {num_cases} test scenarios for a Voice AI Agent handling '{topic}'.
    
    Include a mix of:
    1. Standard Happy Path (Clear audio).
    2. Interruption (User interrupts agent) - Use 'wait_for_agent_speech' followed by 'play_audio' with 'interrupt': true.
    3. Bidirectional/Overlap (User speaks while agent speaks).
    4. Background Noise Environments:
       - Market/Public Space (use 'background_noise': 'market')
       - Heavy Traffic (use 'background_noise': 'traffic')
       - Train Station (use 'background_noise': 'train')
       - Construction Site (use 'background_noise': 'construction')
       - Office (use 'background_noise': 'office')
    5. Continuous Noise (Background noise plays non-stop from start to end).
       - Set 'continuous_background_noise' to one of the types above.
       - Set 'continuous_noise_volume' (e.g., 0.3).
    6. Silence (User is silent).
    
    Start scenarios with 'wait_for_agent_speech' if the agent is expected to greet first, or 'wait' with duration if waiting for a specific event.
    
    Ensure 'action' names match strictly: 'play_audio', 'play_noise', 'wait', 'expect_response', 'wait_for_agent_speech', 'expect_tool_call'.
    For 'play_audio', provide 'transcript'.
    For 'expect_response', provide 'contains_keywords'.
    For scenarios with background noise, set 'background_noise' to one of the allowed types and 'noise_volume' (0.0 to 1.0).
    """

    config = types.GenerateContentConfig(
        temperature=0.7,
        response_mime_type="application/json",
        response_schema=schema
    )

    logger.info("Calling Gemini API...")
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config
    )
    
    return json.loads(response.text)

def generate_usecases(output_file: str, num_cases: int = 5, topic: str = "Customer Service", gemini_key: str = None):
    """
    Generates synthetic use cases for voice agent testing.
    Uses Gemini API if key is provided, otherwise falls back to mock generation.
    """
    api_key = gemini_key or os.getenv("GEMINI_API_KEY")
    
    if api_key and HAS_GEMINI:
        try:
            usecases = generate_with_gemini(api_key, topic, num_cases)
            logger.info(f"Generated {len(usecases)} scenarios using Gemini.")
            
            # Write to file
            with open(output_file, 'w') as f:
                json.dump(usecases, f, indent=2)
            logger.info(f"Saved to {output_file}")
            return
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}. Falling back to mock generation.")
    
    logger.info(f"Generating {num_cases} mock use cases for topic: {topic}")
    
    usecases = []
    
    # Mock LLM Response Generation
    for i in range(1, num_cases + 1):
        case_id = f"GEN_{topic.replace(' ', '_').upper()}_{i:03d}"
        
        # Varied scenario types
        scenario_types = ["Standard", "Noise", "Silence", "Interruption", "Bidirectional", "ContinuousNoise"]
        scen_type = scenario_types[(i-1) % len(scenario_types)]
        
        usecase = {
            "id": case_id,
            "scenario_name": f"{topic} - {scen_type} Scenario {i}",
            "description": f"Automatically generated {scen_type.lower()} test case for {topic}.",
            "steps": []
        }
        
        # Add steps based on type
        if scen_type == "Standard":
            usecase["steps"] = [
                {"action": "play_audio", "transcript": f"Hello, I need help with {topic}."},
                {"action": "expect_response", "contains_keywords": ["help", "assist", "sure"]}
            ]
        elif scen_type == "Noise":
            usecase["steps"] = [
                {"action": "play_audio", "transcript": f"Can you hear me? I am at the {topic.lower()} market.", "background_noise": "market", "noise_volume": 0.6},
                {"action": "expect_response", "contains_keywords": ["hear", "market"]},
                {"action": "play_audio", "transcript": "It is very loud here.", "background_noise": "traffic", "noise_volume": 0.8},
                {"action": "expect_response", "contains_keywords": ["loud", "noise"]}
            ]
        elif scen_type == "ContinuousNoise":
            usecase["continuous_background_noise"] = "traffic"
            usecase["continuous_noise_volume"] = 0.4
            usecase["steps"] = [
                {"action": "play_audio", "transcript": "I'm calling from the car."},
                {"action": "expect_response", "contains_keywords": ["drive", "safe"]},
                {"action": "wait", "duration_ms": 2000},
                {"action": "play_audio", "transcript": "Still there?"},
                {"action": "expect_response", "contains_keywords": ["yes", "here"]}
            ]
        elif scen_type == "Silence":
             usecase["steps"] = [
                {"action": "wait_for_agent_speech"},
                {"action": "wait", "duration_ms": 5000},
                {"action": "expect_response", "contains_keywords": ["hello", "there", "still"]}
            ]
        elif scen_type == "Interruption":
             # Simulating user interrupting the agent
             usecase["steps"] = [
                {"action": "wait_for_agent_speech"},
                {"action": "play_audio", "transcript": "Wait, I have a question.", "interrupt": True},
                {"action": "expect_response", "contains_keywords": ["question", "ahead"]}
            ]
        elif scen_type == "Bidirectional":
             # Simulating both speaking (Agent starts, User overlaps)
             usecase["steps"] = [
                {"action": "play_audio", "transcript": "I want to schedule.", "background_noise": "office", "noise_volume": 0.3},
                {"action": "wait_for_agent_speech"},
                # Speak while agent is likely still speaking
                {"action": "play_audio", "transcript": "Actually, cancel that.", "interrupt": True},
                {"action": "expect_response", "contains_keywords": ["cancel"]}
            ]
        elif scen_type == "Failure":
             usecase["steps"] = [
                {"action": "play_audio", "transcript": "I want something that doesn't exist."},
                {"action": "expect_response", "contains_keywords": ["sorry", "cannot", "don't have"]}
            ]
            
        usecases.append(usecase)

    logger.info(f"Generated {len(usecases)} scenarios.")
    
    # Write to file
    with open(output_file, 'w') as f:
        json.dump(usecases, f, indent=2)
    logger.info(f"Saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate voice agent test cases using LLM")
    parser.add_argument("--output", default="usecases.json", help="Output JSON file path")
    parser.add_argument("--count", type=int, default=5, help="Number of cases to generate")
    parser.add_argument("--topic", default="Dental Booking", help="Domain topic for the agent")
    parser.add_argument("--gemini-key", help="Gemini API Key", required=False)
    
    args = parser.parse_args()
    
    generate_usecases(args.output, args.count, args.topic, args.gemini_key)
