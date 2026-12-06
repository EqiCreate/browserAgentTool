
import json
from urllib.request import Request, urlopen

for model in [
    "qwen3:4b",
    "qwen3:4b-template-test",
    "qwen3:4b-instruct",
]:
    payload = {
        "model": model,
        "messages": [
            {
    "role": "user",
    "content": "计算2+3，只返回数字"
}
        ],
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 128
        }
    }

    req = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    from urllib.request import build_opener, ProxyHandler

    opener = build_opener(ProxyHandler({}))

    with opener.open(req, timeout=120) as response:
        data = json.load(response)

    message = data.get("message", {})

    print("\nMODEL:", model)
    print("CONTENT:", repr(message.get("content")))
    print("THINKING:", repr(message.get("thinking")))
    print("DONE_REASON:", data.get("done_reason"))
    print("OUTPUT TOKENS:", data.get("eval_count"))
