"""One traceable Browser Use 1.0.2 baseline run against books.toscrape.com.

The task passed to the agent deliberately contains no expected answer.  Ground truth
is held only in ``evaluate_answer`` after the agent has completed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from browser_use import Agent, Browser
from browser_use.llm import ChatOpenAI
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE = PROJECT_DIR / "artifacts" / "run-001"
PROFILE_DIR = WORKSPACE / "chromium-profile"
TRACE_PATH = WORKSPACE / "trace.json"

TASK = """Open https://books.toscrape.com/.
Go to the Science category.
Find the cheapest book in that category.
Open that book's product detail page.
Return:
- title
- price in GBP
- availability
- UPC

Do not add anything to the basket."""


def plain(value: Any) -> Any:
    """Make public Pydantic AI message values JSON-friendly without private access."""
    if is_dataclass(value):
        return plain(asdict(value))
    if hasattr(value, "model_dump"):
        return plain(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def text_content(part: Any) -> str:
    content = getattr(part, "content", "")
    if isinstance(content, str):
        return content
    return json.dumps(plain(content), ensure_ascii=False)


def trace_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Extract only the documented ModelRequest/ModelResponse transcript surface."""
    events: list[dict[str, Any]] = []
    step = 0
    for message_index, message in enumerate(messages, start=1):
        if isinstance(message, ModelResponse):
            step += 1
            event: dict[str, Any] = {
                "kind": "model_response",
                "message_index": message_index,
                "step": step,
                "model_name": message.model_name,
                "usage": plain(message.usage),
                "parts": [],
            }
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    event["parts"].append(
                        {"kind": "tool_call", "tool_name": part.tool_name, "args": plain(part.args)}
                    )
                elif isinstance(part, TextPart):
                    event["parts"].append({"kind": "text", "content": part.content})
                elif isinstance(part, ThinkingPart):
                    event["parts"].append({"kind": "thinking", "content": text_content(part)})
                else:
                    event["parts"].append({"kind": type(part).__name__, "content": text_content(part)})
            events.append(event)
        elif isinstance(message, ModelRequest):
            tool_returns = []
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    tool_returns.append(
                        {
                            "tool_name": part.tool_name,
                            "tool_call_id": part.tool_call_id,
                            "content": text_content(part),
                        }
                    )
            if tool_returns:
                events.append(
                    {
                        "kind": "tool_returns",
                        "message_index": message_index,
                        "after_step": step,
                        "returns": tool_returns,
                    }
                )
    return events


def evaluate_answer(answer: str | None) -> dict[str, Any]:
    """Deterministic evaluator; these expected values are never provided to the agent."""
    normalized = (answer or "").casefold()
    fields = {
        "title": "the origin of species" in normalized,
        "price_gbp": "10.01" in normalized and ("gbp" in normalized or "£" in (answer or "")),
        "availability": "in stock" in normalized and "7 available" in normalized,
        "upc": "0345872b14f9e774" in normalized,
    }
    return {"pass": all(fields.values()), "fields": fields}


def print_trace(events: list[dict[str, Any]]) -> None:
    for event in events:
        if event["kind"] == "model_response":
            usage = event["usage"]
            print(
                f"\n=== ModelResponse step {event['step']} | model={event['model_name']} "
                f"| input={usage.get('input_tokens', 0)} output={usage.get('output_tokens', 0)} ==="
            )
            for part in event["parts"]:
                if part["kind"] == "tool_call":
                    print(f"ToolCallPart {part['tool_name']}: {json.dumps(part['args'], ensure_ascii=False)}")
                else:
                    print(f"{part['kind']}: {part.get('content', '')}")
        else:
            print(f"\n--- ToolReturnPart(s) after step {event['after_step']} ---")
            for returned in event["returns"]:
                print(f"{returned['tool_name']}: {returned['content']}")


def main() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Browser('chromium') launches an isolated local browser. The explicit profile is
    # inside this experiment workspace, never the user's existing Chrome profile.
    browser = Browser("chromium", headless=False, user_data_dir=PROFILE_DIR)
    llm = ChatOpenAI(
        "qwen3:4b-instruct",
        api_key="ollama",
        base_url="http://127.0.0.1:11434/v1",
    )
    agent = Agent(TASK, llm=llm, browser=browser, workspace=WORKSPACE)

    started = perf_counter()
    try:
        result = agent.run_sync(max_steps=25, timeout=600)
    finally:
        agent.close_sync()
    wall_latency_s = perf_counter() - started

    events = trace_messages(result.messages)
    answer = result.final_result()
    evaluation = evaluate_answer(answer)
    record = {
        "task": TASK,
        "browser": {"kind": "chromium", "headless": False, "user_data_dir": str(PROFILE_DIR)},
        "model": {"tag": "qwen3:4b-instruct", "base_url": "http://127.0.0.1:11434/v1"},
        "result": {
            "status": result.status,
            "success": result.success,
            "steps": result.number_of_steps(),
            "duration_s": result.total_duration_seconds(),
            "wall_latency_s": wall_latency_s,
            "usage": plain(result.usage),
            "error": result.error,
            "answer": answer,
        },
        "evaluation": evaluation,
        "trajectory": events,
    }
    TRACE_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print_trace(events)
    print("\n=== FINAL ===")
    print(json.dumps(record["result"], ensure_ascii=False, indent=2))
    print("=== EVALUATOR ===")
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))
    print(f"Trace saved to {TRACE_PATH}")


if __name__ == "__main__":
    main()
