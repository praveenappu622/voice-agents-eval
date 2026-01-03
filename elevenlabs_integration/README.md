# ElevenLabs Agent Integration

This directory contains scripts to integrate with the ElevenLabs Agents Platform Testing API.

## Components

1.  **`client.py`**: A Python client for the ElevenLabs ConvAI Testing API.
    *   Creates tests (`POST /agents/{id}/tests`)
    *   Runs tests (`POST /agents/{id}/tests/run`)
    *   Fetches results (`POST /agents/{id}/tests/summaries`)

2.  **`gemini_generator.py`**: A test case generator using Google's Gemini API.
    *   Generates semantic test cases (Chat History, Success Conditions) based on a topic.

3.  **`run_workflow.py`**: The main orchestration script.
    *   Generates a test case.
    *   Uploads it to ElevenLabs.
    *   Triggers a test run.
    *   Fetches and saves the results.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r ../requirements.txt
    ```

2.  **Environment Variables**:
    Create a `.env` file in the root or set these variables:
    ```bash
    ELEVENLABS_API_KEY=your_xi_api_key
    ELEVENLABS_AGENT_ID=your_agent_id
    GEMINI_API_KEY=your_gemini_key
    ```

## Usage

Run the workflow script to generate and execute a test:

```bash
python run_workflow.py --topic "Pizza Ordering" --count 1
```

Or specify keys inline:

```bash
python run_workflow.py --topic "Tech Support" --api-key "..." --agent-id "..." --gemini-key "..."
```

## Output

*   Logs will show the progress.
*   Results will be saved to `elevenlabs_test_results.json`.
