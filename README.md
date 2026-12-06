# Browser Agent baseline

An isolated Browser Use 1.0.2 experiment. It uses a fresh local Chromium profile,
not Browser Use Cloud and not an existing Chrome profile.

Run once with:

```sh
.venv/bin/python browser_agent_baseline.py
```

The resulting public Browser Use transcript is saved under `artifacts/run-001/trace.json`.
