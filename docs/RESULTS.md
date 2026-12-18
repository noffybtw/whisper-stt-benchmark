# Results
Every number in README.md comes from a row below. Raw output of each run is in results/<run-id>/.

| ID | Metric | Value | Unit | Command | Date (UTC) | Environment | Commit | Raw |
|----|--------|-------|------|---------|------------|-------------|--------|-----|

## Environments
E1: Linux x86_64, 6 vCPU, 11 GB RAM, Python 3.12.3, no LLM and no network (local faster-whisper models, int8 CPU), dependency versions as in requirements.lock (pip freeze of the tested venv); the rows of the measurement are added with the results commit.

## Live-call budget
Cap for this repo: 0 calls. Used: 0 (run ids: none). Provider: none; no LLM is called and the Groq adapter was never run.
Calls that failed or were retried count toward the cap.
