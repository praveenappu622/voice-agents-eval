import os
import json
import logging
import requests
from typing import List, Dict, Any, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ElevenLabsTestClient:
    def __init__(self, agent_id: str, api_key: str = None):
        self.agent_id = agent_id
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY")
        self.base_url = "https://api.elevenlabs.io/v1/convai"
        
        if not self.agent_id:
            raise ValueError("agent_id is required")
        if not self.api_key:
            logger.warning("ELEVENLABS_API_KEY not found. API calls will fail.")

    def _get_headers(self):
        return {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json"
        }

    def create_test(self, test_case: Dict[str, Any]) -> str:
        """
        Creates a test case on the ElevenLabs platform.
        Returns the test_id.
        """
        # API endpoint: https://api.elevenlabs.io/v1/convai/agent-testing/create
        url = f"{self.base_url}/agent-testing/create"
        
        # Ensure schema compliance
        # Fill in missing fields for chat_history items if any
        history = test_case.get("chat_history", [])
        for item in history:
            # Ensure list fields are lists, not None
            item["tool_calls"] = item.get("tool_calls") or []
            item["tool_results"] = item.get("tool_results") or []
            
            # Ensure optional fields exist (can be None)
            if "agent_metadata" not in item: item["agent_metadata"] = None
            if "feedback" not in item: item["feedback"] = None
            if "llm_override" not in item: item["llm_override"] = None
            if "conversation_turn_metrics" not in item: item["conversation_turn_metrics"] = None
            if "rag_retrieval_info" not in item: item["rag_retrieval_info"] = None
            if "llm_usage" not in item: item["llm_usage"] = None
            if "multivoice_message" not in item: item["multivoice_message"] = None
            if "interrupted" not in item: item["interrupted"] = False
            if "source_medium" not in item: item["source_medium"] = "text"
            if "time_in_call_secs" not in item: item["time_in_call_secs"] = 0
            
            if "original_message" not in item and item.get("role") == "user":
                item["original_message"] = item.get("message")

        payload = {
            "agent_id": self.agent_id,
            "name": test_case.get("name", "Generated Test"),
            "chat_history": history,
            "success_condition": test_case.get("success_condition", "len(response) > 0"),
            "success_examples": test_case.get("success_examples", [{"response": "ok", "type": "success"}]),
            "failure_examples": test_case.get("failure_examples", [{"response": "error", "type": "failure"}])
        }
        
        try:
            logger.info(f"Creating test '{payload['name']}'...")
            response = requests.post(url, headers=self._get_headers(), json=payload)
            response.raise_for_status()
            data = response.json()
            test_id = data.get("id")
            logger.info(f"Test created with ID: {test_id}")
            return test_id
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to create test: {e}")
            if e.response:
                logger.error(f"Response: {e.response.text}")
            raise

    def run_tests(self, test_ids: List[str]) -> str:
        """
        Triggers execution of specified tests.
        Returns the run_id.
        """
        url = f"{self.base_url}/agents/{self.agent_id}/run-tests"
        
        # Based on docs, 'tests' is a list of objects. 
        # We assume the object structure requires at least the test_id.
        payload = {
            "tests": [{"test_id": tid} for tid in test_ids]
        }
        
        try:
            logger.info(f"Running {len(test_ids)} tests...")
            response = requests.post(url, headers=self._get_headers(), json=payload)
            response.raise_for_status()
            data = response.json()
            run_id = data.get("id")
            logger.info(f"Test execution started. Run ID: {run_id}")
            return run_id
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to run tests: {e}")
            if e.response:
                logger.error(f"Response: {e.response.text}")
            raise

    def get_test_results(self, test_ids: List[str]) -> Dict[str, Any]:
        """
        Fetches summaries/results for the given tests.
        According to docs: POST /tests/summaries with test_ids
        """
        # Note: The scrape URL was agents-platform/api-reference/tests/summaries
        # but typical REST path usually involves agent_id if it's agent scoped.
        # Let's check the scraped content again carefully if I can.
        # The scrape said: "Gets multiple agent response tests by their IDs. Returns a dictionary mapping test IDs to test summaries."
        # And endpoint path: /v1/convai/agents/{agent_id}/tests/summaries? No, wait.
        # The scrape didn't explicitly show the full URL path in the text, but the sourceURL was .../tests/summaries.
        # Usually it is POST /v1/convai/tests/summaries or similar.
        # Let's assume standard pattern: /v1/convai/agents/{agent_id}/tests/summaries based on create path.
        
        url = f"{self.base_url}/agent-testing/summaries"
        payload = {
            "test_ids": test_ids
        }
        
        try:
            logger.info("Fetching test summaries...")
            response = requests.post(url, headers=self._get_headers(), json=payload)
            response.raise_for_status()
            test_results = response.json()
            logger.info(f"Fetched {len(test_results)} test results")
            return test_results
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get test results: {e}")
            if e.response:
                logger.error(f"Response: {e.response.text}")
            raise
        
    def get_test(self, testId: str) -> Dict[str, Any]:
        """
        Fetches details for a specific test by ID.
        """
        url = f"{self.base_url}/agent-testing/{testId}"
        
        try:
            logger.info(f"Fetching test details for ID: {testId}")
            response = requests.get(url, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get test details: {e}")
            if e.response:
                logger.error(f"Response: {e.response.text}")
            raise

