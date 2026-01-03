import os
import json
import logging
from google import genai
from google.genai import types
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GeminiTestGenerator:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            logger.warning("GEMINI_API_KEY not found. Generator will fail if called.")
        else:
            self.client = genai.Client(api_key=self.api_key)
            self.model = "gemini-3-pro-preview"
            
            # Define Schema
            self.schema = types.Schema(
                type=types.Type.OBJECT,
                required=["name", "chat_history", "success_condition", "success_examples", "failure_examples"],
                properties={
                    "name": types.Schema(type=types.Type.STRING),
                    "chat_history": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            required=["role", "message"],
                            properties={
                                "role": types.Schema(type=types.Type.STRING, enum=["user", "agent"]),
                                "message": types.Schema(type=types.Type.STRING),
                                "time_in_call_secs": types.Schema(type=types.Type.INTEGER),
                                "interrupted": types.Schema(type=types.Type.BOOLEAN),
                                "original_message": types.Schema(type=types.Type.STRING, nullable=True),
                                "source_medium": types.Schema(type=types.Type.STRING, nullable=True)
                            }
                        )
                    ),
                    "success_condition": types.Schema(type=types.Type.STRING),
                    "success_examples": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            required=["response", "type"],
                            properties={
                                "response": types.Schema(type=types.Type.STRING),
                                "type": types.Schema(type=types.Type.STRING, enum=["success"])
                            }
                        )
                    ),
                    "failure_examples": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            required=["response", "type"],
                            properties={
                                "response": types.Schema(type=types.Type.STRING),
                                "type": types.Schema(type=types.Type.STRING, enum=["failure"])
                            }
                        )
                    )
                }
            )

            self.config = types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json",
                response_schema=self.schema
            )

            # Define Batch Schema
            self.batch_schema = types.Schema(
                type=types.Type.ARRAY,
                items=self.schema
            )
            
            self.batch_config = types.GenerateContentConfig(
                temperature=0.7,
                response_mime_type="application/json",
                response_schema=self.batch_schema
            )

    def generate_test_cases_batch(self, topic: str, count: int) -> List[Dict[str, Any]]:
        """
        Generates multiple test cases in a single batch.
        """
        prompt = f"""
        Generate {count} distinct test cases for a Voice AI Agent handling '{topic}'.
        The conversations should be realistic and varied.
        
        Requirements for each test case:
        1. 'success_condition': Must be a Python boolean expression evaluating 'response'. 
           Example: "response.lower().startswith('sure') or 'booked' in response.lower()"
        2. 'chat_history':
           - 'role': 'user' or 'agent'
           - 'message': Text content
           - 'time_in_call_secs': integer (e.g. 0, 5, 10)
           - 'source_medium': 'text'
           - 'interrupted': false
           - 'original_message': same as 'message' (for user)
        3. 'success_examples' & 'failure_examples':
           - Must include 'response' (string) and 'type' ('success' or 'failure')
        """

        try:
            logger.info(f"Batch generating {count} test cases for topic: {topic}")
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self.batch_config
            )
            
            text = response.text.strip()
            test_cases = json.loads(text)
            logger.info(f"Successfully generated {len(test_cases)} test cases")
            return test_cases
            
        except Exception as e:
            logger.error(f"Failed to generate batch test cases: {e}")
            return []

    def generate_test_case(self, topic: str) -> Dict[str, Any]:
        """
        Generates a test case compatible with ElevenLabs Agents Test API.
        """
        prompt = f"""
        Generate a test case for a Voice AI Agent handling '{topic}'.
        The conversation should be realistic.
        
        Requirements:
        1. 'success_condition': Must be a Python boolean expression evaluating 'response'. 
           Example: "response.lower().startswith('sure') or 'booked' in response.lower()"
        2. 'chat_history':
           - 'role': 'user' or 'agent'
           - 'message': Text content
           - 'time_in_call_secs': integer (e.g. 0, 5, 10)
           - 'source_medium': 'text'
           - 'interrupted': false
           - 'original_message': same as 'message' (for user)
        3. 'success_examples' & 'failure_examples':
           - Must include 'response' (string) and 'type' ('success' or 'failure')
        """

        try:
            logger.info(f"Generating test case for topic: {topic}")
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self.config
            )
            
            # With structured output, response.text should be valid JSON
            text = response.text.strip()
            test_case = json.loads(text)
            logger.info("Successfully generated test case")
            return test_case
            
        except Exception as e:
            logger.error(f"Failed to generate test case: {e}")
            # Fallback
            return {
                "name": f"Manual {topic} Test",
                "chat_history": [
                    {
                        "role": "user", 
                        "message": "Hello", 
                        "time_in_call_secs": 0,
                        "source_medium": "text",
                        "interrupted": False
                    },
                    {
                        "role": "agent", 
                        "message": "Hi", 
                        "time_in_call_secs": 2,
                        "source_medium": "text",
                        "interrupted": False
                    },
                    {
                        "role": "user", 
                        "message": f"I want {topic}", 
                        "time_in_call_secs": 5,
                        "source_medium": "text",
                        "interrupted": False
                    }
                ],
                "success_condition": "Agent helps.",
                "success_examples": [{"response": "Sure", "type": "success"}],
                "failure_examples": [{"response": "No", "type": "failure"}]
            }

if __name__ == "__main__":
    generator = GeminiTestGenerator()
    case = generator.generate_test_case("Pizza Ordering")
    print(json.dumps(case, indent=2))
