"""One traceable Browser Use 1.0.2 baseline run against books.toscrape.com.

The task passed to the agent deliberately contains no expected answer.  Ground truth
is held only in ``evaluate_answer`` after the agent has completed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from browser_use import Agent, Browser
import httpx
import httpx2
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import OpenAICodexProvider
from browser_use.llm import compatible_profile
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_TAG = "qwen3:4b-instruct"
BASE_URL = "http://127.0.0.1:11434/v1"


def new_workspace() -> Path:
    artifacts = PROJECT_DIR / "artifacts"
    artifacts.mkdir(exist_ok=True)
    number = 1
    while True:
        workspace = artifacts / f"run-{number:03d}"
        try:
            workspace.mkdir()
            return workspace
        except FileExistsError:
            number += 1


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
    return json.dumps(plain(content), ensure_ascii=False, default=str)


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


async def main(*, codex: bool = False) -> None:
    workspace = new_workspace()
    profile_dir = workspace / "chromium-profile"
    trace_path = workspace / "trace.json"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(workspace / "run.log"), logging.StreamHandler()],
        force=True,
    )

    # Capture the actual API input delta, including any image or retry instructions.
    requests = []

    async def on_request(request: httpx.Request) -> None:
        # OAuth refreshes can use the same client. Trace only model endpoint inputs.
        if not request.url.path.endswith(("/chat/completions", "/responses")):
            return
        body = json.loads(request.content)
        if codex:
            items = body["input"]
            boundary = max((i for i, item in enumerate(items)
                            if item.get("type") == "function_call" or item.get("role") == "assistant"), default=-1)
            entry = {"instructions": body.get("instructions"), "input_since_last_reply": items[boundary + 1:]}
        else:
            messages = body["messages"]
            last_reply = max((i for i, msg in enumerate(messages) if msg["role"] == "assistant"), default=-1)
            entry = {"input_since_last_reply": messages[last_reply + 1:]}
        requests.append(entry)
        request.extensions["trace_started"] = perf_counter()

    async def on_response(response) -> None:
        if "trace_started" in response.request.extensions:
            requests[-1].update(status=response.status_code,
                                time_to_headers_s=perf_counter() - response.request.extensions["trace_started"])

    browser = Browser("chromium", headless=False, user_data_dir=profile_dir)
    hooks = {"request": [on_request], "response": [on_response]}
    client_context = (httpx2.AsyncClient(timeout=120, event_hooks=hooks) if codex else
                      httpx.AsyncClient(timeout=120, trust_env=False, event_hooks=hooks))
    async with client_context as client:
        if codex:
            provider = OpenAICodexProvider(http_client=client)
            llm = OpenAICodexModel("gpt-5.6-luna", provider=provider)
            model_info = {"tag": llm.model_name, "provider": provider.name, "base_url": str(provider.base_url)}
        else:
            provider = OpenAIProvider(base_url=BASE_URL, api_key="ollama", http_client=client)
            llm = OpenAIChatModel(MODEL_TAG, provider=provider, profile=compatible_profile())
            model_info = {"tag": MODEL_TAG, "base_url": BASE_URL}
        agent = Agent(TASK, llm=llm, browser=browser, workspace=workspace)
        started = perf_counter()
        try:
            result = await agent.run(max_steps=25, timeout=600)
        finally:
            await agent.close()
        wall_latency_s = perf_counter() - started

    events = trace_messages(result.messages)
    answer = result.final_result()
    evaluation = evaluate_answer(answer)
    record = {
        "task": TASK,
        "browser": {"kind": "chromium", "headless": False, "user_data_dir": str(profile_dir)},
        "model": model_info,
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
        "requests": requests,
        "messages": ModelMessagesTypeAdapter.dump_python(result.messages, mode="json"),
    }
    trace_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print_trace(events)
    print("\n=== FINAL ===")
    print(json.dumps(record["result"], ensure_ascii=False, indent=2))
    print("=== EVALUATOR ===")
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))
    print(f"Trace saved to {trace_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--codex", action="store_true", help="Use the day2 ChatGPT subscription model")
    asyncio.run(main(codex=parser.parse_args().codex))
