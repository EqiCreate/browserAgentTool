# Browser Agent baseline

An isolated Browser Use 1.0.2 experiment. It uses a fresh local Chromium profile,
not Browser Use Cloud and not an existing Chrome profile.

Run once with:

```sh
.venv/bin/python browser_agent_baseline.py
```

Each invocation creates the first unused `artifacts/run-NNN/` directory with its own
Chromium profile, `trace.json` and `run.log`. The trace includes public Browser Use
messages and the new model input sent with each local Ollama request.
Use the project interpreter directly after moving this directory.
