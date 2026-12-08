"""One headed, deterministic Books to Scrape run using the installed Chrome channel."""
from contextlib import contextmanager
from decimal import Decimal
from importlib.metadata import version
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

from playwright.sync_api import sync_playwright

HOME = "https://books.toscrape.com/"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


@contextmanager
def stage(events, action, page=None, selector=None):
    item = {"action": action, "selector": selector, "url_before": page.url if page else None}
    events.append(item)
    start = perf_counter()
    try:
        yield item
    except Exception as exc:
        item["error"] = repr(exc)
        raise
    finally:
        item["seconds"] = perf_counter() - start
        item["url_after"] = page.url if page else None
        logging.info("%s", json.dumps(item, ensure_ascii=False))


def run_task(page, events, coverage):
    with stage(events, "open homepage", page) as s:
        page.goto(HOME)
        s["title"] = page.title()
    with stage(events, "click category", page, "role=link[name=Science], exact") as s:
        link = page.get_by_role("link", name="Science", exact=True)
        s["count"] = link.count()
        link.click()
        page.wait_for_load_state()
        s["title"] = page.title()

    candidates = []
    seen = set()
    while True:
        with stage(events, "collect category page", page, "article.product_pod; h3 a; .price_color") as s:
            if page.url in seen:
                raise ValueError("Pagination loop")
            seen.add(page.url)
            if len(seen) == 1:
                total = page.locator("form.form-horizontal strong").first
                if total.count():
                    label = total.inner_text().strip()
                    if label.isdecimal():
                        coverage["declared_total"] = int(label)
            cards = page.locator("article.product_pod")
            cards.first.wait_for()
            rows = cards.evaluate_all("""cards => cards.map(card => {
                const a = card.querySelector('h3 a');
                return {title:a.title, url:a.href, price:card.querySelector('.price_color').textContent.trim()};
            })""")
            s.update(count=len(rows), books=rows)
            candidates.extend(rows)
            coverage.update(pages=len(seen), candidates=len(candidates))
        with stage(events, "check next page", page, "li.next a") as s:
            next_link = page.locator("li.next a")
            s["count"] = next_link.count()
            coverage["pagination_checked"] = True
            if s["count"] == 0:
                coverage["reached_last_page"] = True
                break
            next_link.click()
            page.wait_for_load_state()
    with stage(events, "select minimum GBP price", page) as s:
        def gbp(book):
            if not book["price"].startswith("£"):
                raise ValueError(f"Unexpected currency: {book['price']}")
            return Decimal(book["price"][1:])
        coverage["unique_product_urls"] = len({book["url"] for book in candidates})
        if "declared_total" in coverage and coverage["unique_product_urls"] != coverage["declared_total"]:
            raise ValueError("Observed books do not cover the displayed category total")
        winner = min(candidates, key=gbp)
        s.update(count=len(candidates), rule="min by Decimal GBP; first on ties", selected=winner)
    with stage(events, "open selected product", page) as s:
        page.goto(winner["url"])
        s["title"] = page.title()
    with stage(events, "read product details", page) as s:
        fields = {
            "title": page.locator(".product_main h1"),
            "price": page.locator(".product_main .price_color"),
            "availability": page.locator(".product_main .availability"),
            "UPC": page.locator("table tr").filter(has=page.locator('th:text-is("UPC")')).locator("td"),
        }
        s["locators"] = {k: str(v) for k, v in fields.items()}
        s["counts"] = {k: v.count() for k, v in fields.items()}
        answer = {k: " ".join(v.inner_text().split()) for k, v in fields.items()}
        s["answer"] = answer
        return answer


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


def main():
    start = perf_counter()
    number = 1
    while True:
        folder = ARTIFACTS / f"playwright-{number:03d}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    logging.basicConfig(filename=folder / "run.log", level=logging.INFO, format="%(asctime)s %(message)s")
    events = []
    coverage = {"pagination_checked": False, "reached_last_page": False, "pages": 0, "candidates": 0}
    result = {"answer": None, "coverage": coverage, "playwright": version("playwright"), "error": None}
    try:
        with sync_playwright() as driver:
            with stage(events, "launch headed Chrome") as s:
                ctx = driver.chromium.launch_persistent_context(folder / "chromium-profile", channel="chrome", headless=False)
                s["browser_version"] = ctx.browser.version
            task_start = perf_counter()
            try:
                result["answer"] = run_task(ctx.pages[0], events, coverage)
            finally:
                result["task_seconds"] = perf_counter() - task_start
                with stage(events, "close browser"):
                    ctx.close()
    except Exception as exc:
        logging.exception("Run failed")
        result["error"] = repr(exc)
    result["evaluation"] = evaluate_answer(json.dumps(result["answer"], ensure_ascii=False))
    result["launch_seconds"] = next((s["seconds"] for s in events if s["action"] == "launch headed Chrome"), None)
    result["wall_seconds"] = perf_counter() - start
    for name, value in [("result", result), ("trace", events)]:
        (folder / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    logging.info("Result %s", result)
    print(folder, result)
    return 0 if result["evaluation"]["pass"] and not result["error"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
