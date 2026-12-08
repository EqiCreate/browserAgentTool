"""Deterministic Run-002 homepage probe. Run with .venv/bin/python probe_browser_environment.py."""
import asyncio
from collections import Counter
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from browser_use import Browser

ROOT = Path(__file__).resolve().parent
HOME_URL = "https://books.toscrape.com/"
PREDICATE = "node['role'] == 'link' and 'Science' in node['name']"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def history():
    trace = json.loads((ROOT / "artifacts/run-002/trace.json").read_text())
    steps = {}
    for event in trace["trajectory"]:
        n = event.get("step", event.get("after_step"))
        if n not in (1, 3, 4, 5):
            continue
        step = steps.setdefault(str(n), {})
        if event["kind"] == "model_response":
            step["code"] = json.loads(event["parts"][0]["args"])["code"]
        else:
            step["returns"] = event["returns"]
    if f"if {PREDICATE}:" not in steps["3"]["code"]:
        raise ValueError("Run-002 predicate differs from the replay")
    return {"steps": steps, "original_condition": PREDICATE,
            "instructions": [m["content"] for m in trace["requests"][0]["input_since_last_reply"]
                             if m["role"] == "system"]}


def field_types(nodes, path):
    counts = Counter()
    for node in nodes:
        value = node
        for field in path.split("."):
            if not isinstance(value, dict) or field not in value:
                counts["missing"] += 1
                break
            value = value[field]
        else:
            counts[type(value).__name__] += 1
    return dict(counts)


def ax_value(node, field):
    value = node.get(field)
    return value.get("value") if isinstance(value, dict) else value


def exact_category(candidates):
    matches = [n for n in candidates if ax_value(n, "name") == "Science"]
    return {"count": len(matches), "matches": matches}


def observe(folder):
    from browser_harness.helpers import cdp, goto_url, js, new_tab, page_info, wait_for_load

    result = {"history": history()}
    try:
        new_tab(HOME_URL)
        if not wait_for_load():
            raise TimeoutError("Homepage load")
        result["before"] = page_info()
        tree = cdp("Accessibility.getFullAXTree")
        save(folder / "raw_ax_tree.json", tree)
        nodes = tree["nodes"]
        fields = ["role", "role.value", "name", "name.value", "backendDOMNodeId", "nodeId", "ignored"]
        result["ax"] = {
            "count": len(nodes), "first_10": nodes[:10],
            "field_types": {key: field_types(nodes, key) for key in fields},
            "science_anywhere": [n for n in nodes if "science" in json.dumps(n).casefold()],
        }

        original = []
        predicate_error = None
        try:
            for node in nodes:
                if node['role'] == 'link' and 'Science' in node['name']:
                    original.append(node)
        except (KeyError, TypeError) as exc:
            predicate_error = repr(exc)
        result["original"] = {"count": len(original), "matches": original, "predicate_error": predicate_error,
                              "historical_guard_would_raise": not original and predicate_error is None}
        fixed = [n for n in nodes if ax_value(n, "role") == "link"
                 and isinstance(ax_value(n, "name"), str) and "Science" in ax_value(n, "name")]
        result["corrected"] = {"count": len(fixed), "matches": fixed, "exact": exact_category(fixed)}

        links = js("Array.from(document.links, a => ({text:a.innerText.trim(), "
                   "href:a.getAttribute('href'), url:a.href}))")
        save(folder / "raw_links.json", links)
        dom = [a for a in links if a["text"] == "Science"]
        result["dom"] = {"link_count": len(links), "science": dom}
        # Use only an unambiguous observed same-origin href for the one navigation.
        if len(dom) == 1 and urlsplit(dom[0]["url"])[:2] == urlsplit(HOME_URL)[:2]:
            goto_url(dom[0]["url"])
            if not wait_for_load():
                raise TimeoutError("Category load")
            result["after"] = page_info()
            result["navigation_verified"] = (result["after"]["url"] == dom[0]["url"]
                                             and "Science" in result["after"]["title"])
        logging.info("Homepage %s; nodes %d; original %d; corrected %d; destination %s",
                     result["before"], len(nodes), len(original), len(fixed), result.get("after"))
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        save(folder / "probe_result.json", result)


async def main():
    number = 1
    while True:
        folder = ROOT / "artifacts" / f"probe-{number:03d}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    browser = Browser("chromium", headless=False, user_data_dir=folder / "chromium-profile")
    with (folder / "probe.log").open("w") as log:
        try:
            env = await browser.start()
            # Helpers bind to the named daemon at import time, as in the REPL worker.
            subprocess.run([sys.executable, __file__, "--observe", str(folder)], check=True,
                           env={**os.environ, **env, "BH_AGENT_WORKSPACE": str(folder)},
                           stdout=log, stderr=subprocess.STDOUT)
        finally:
            await browser.stop()
            print("Browser.stop() returned", file=log)
    print(folder)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--observe":
        logging.basicConfig(level=logging.INFO, force=True)
        observe(Path(sys.argv[2]))
    else:
        asyncio.run(main())
