import os
import time
import argparse
import logging
import json
from dotenv import load_dotenv
from gemini_generator import GeminiTestGenerator
from client import ElevenLabsTestClient

# Load env vars
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="ElevenLabs Agent Testing Workflow")
    parser.add_argument("--agent-id", help="ElevenLabs Agent ID", required=False)
    parser.add_argument("--topic", default="Customer Service", help="Topic for test case generation")
    parser.add_argument("--count", type=int, default=1, help="Number of test cases to generate and run")
    parser.add_argument("--api-key", help="ElevenLabs API Key", required=False)
    parser.add_argument("--gemini-key", help="Gemini API Key", required=False)
    
    args = parser.parse_args()
    
    # Configuration
    agent_id = args.agent_id or os.getenv("ELEVENLABS_AGENT_ID")
    xi_api_key = args.api_key or os.getenv("ELEVENLABS_API_KEY")
    gemini_key = args.gemini_key or os.getenv("GEMINI_API_KEY")
    
    if not agent_id:
        logger.error("Agent ID is required (arg or env var)")
        return
    if not xi_api_key:
        logger.error("ElevenLabs API Key is required")
        return

    # Initialize components
    gemini = GeminiTestGenerator(api_key=gemini_key)
    client = ElevenLabsTestClient(agent_id=agent_id, api_key=xi_api_key)
    
    created_test_ids = []
    
    # 1. Generate & Create Tests
    logger.info("--- Phase 1: Generating & Creating Tests ---")
    
    try:
        logger.info(f"Batch generating {args.count} test cases for topic: {args.topic}...")
        test_cases = gemini.generate_test_cases_batch(args.topic, args.count)
        
        for i, test_case in enumerate(test_cases):
            logger.info(f"Processing test case {i+1}/{len(test_cases)}...")
            print(f"Generated test case: {json.dumps(test_case, indent=2)[:200]}...")
            
            # Create on ElevenLabs
            test_id = client.create_test(test_case)
            if test_id:
                created_test_ids.append(test_id)
                
    except Exception as e:
        logger.error(f"Error in batch generation/creation: {e}")

    if not created_test_ids:
        logger.error("No tests created successfully. Exiting.")
        return

    # 2. Run Tests
    logger.info("--- Phase 2: Running Tests ---")
    try:
        # Note: The 'run' endpoint starts execution. It might be async.
        # The response gives a run_id/execution ID. 
        # But to check results, we usually look at test summaries or history.
        # The client.get_test_results fetches 'summaries'.
        
        run_id = client.run_tests(created_test_ids)
        logger.info(f"Tests triggered successfully. Run ID: {run_id}")
        
    except Exception as e:
        logger.error(f"Failed to run tests: {e}")
        return

    # 3. Poll for Results (Optional/Simple implementation)
    # Since we don't have a specific 'get_run_status' endpoint scraped, 
    # we will try to fetch the summaries after a short delay to see if they updated.
    # In a real scenario, we might need to poll an execution status endpoint.
    
    logger.info("--- Phase 3: Fetching Results (Waiting 10s...) ---")
    time.sleep(10) # Wait for agent to process (mock wait)
    
    try:
        results = client.get_test_results(created_test_ids)
        print("\n=== Test Results Summary ===")
        print(json.dumps(results, indent=2))

        all_details = {}
        for test_id in created_test_ids:
            getResult = client.get_test(test_id)
            print(f"\n=== Test Details for ID: {test_id} ===")
            print(json.dumps(getResult, indent=2))
            all_details[test_id] = getResult
            
        # Save all details to file
        combined_result = {
            "test_ids": created_test_ids,
            "summaries": results,
            "details": all_details
        }
        
        with open("elevenlabs_test_results.json", "w") as f:
            json.dump(combined_result, f, indent=2)
        logger.info("Results saved to elevenlabs_test_results.json")
        
    except Exception as e:
        logger.error(f"Failed to fetch results: {e}")

if __name__ == "__main__":
    main()
