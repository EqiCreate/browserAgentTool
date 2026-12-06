#!/usr/bin/env python3
"""Local Qwen thinking vs instruct benchmark. Python stdlib only."""
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError, URLError

API_BASE = 'http://127.0.0.1:11434'
MODELS = ['qwen3:4b', 'qwen3:4b-instruct']
REPEATS = 1  # First pass; change to 3 after checking outputs.
OPTIONS = {'temperature': 0, 'seed': 42, 'num_ctx': 4096, 'num_predict': 1536}
TESTS = [
    {'id': 'math_01', 'type': 'exact', 'prompt': '计算17*23，只返回数字。', 'expected': '391'},
    {'id': 'math_02', 'type': 'exact', 'prompt': '计算19*24，只返回数字。', 'expected': '456'},
    {'id': 'math_03', 'type': 'exact', 'prompt': '计算2+3，只返回数字。', 'expected': '5'},
    {'id': 'metric_01', 'type': 'exact', 'prompt': '某分类器对100个样本预测正确80个。准确率是多少？仅输出百分数（如80%）。', 'expected': '80%'},
    {'id': 'json_01', 'type': 'json', 'prompt': '把以下信息转为JSON对象，只有product、region、amount三个字段，不要解释，也不要Markdown代码块：产品Laptop，地区North，销售额1500。', 'expected': {'product': 'Laptop', 'region': 'North', 'amount': 1500}},
    {'id': 'etl_01', 'type': 'manual', 'prompt': '销售表sales(product, region, amount)中每行是一次交易。请先按(region, product)求每个产品在各地区的累计销售额，再仅保留累计销售额>1000的产品，最后按地区求这些产品的总销售额。给出操作顺序和SQL。回答不超过180字。'},
]

# Ignore proxy environment for loopback traffic (avoids Clash/HTTP proxy 502).
OPENER = build_opener(ProxyHandler({}))

def fetch(method, path, payload=None, timeout=300):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
    request = Request(API_BASE + path, data=data, method=method,
                      headers={'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def separate_answer(message):
    """Record raw content untouched. Separate leaked <think> segments conservatively."""
    content = message.get('content') or ''
    thinking = message.get('thinking') or ''
    final = content
    if '</think>' in content:
        prefix, suffix = content.rsplit('</think>', 1)
        if not thinking:
            thinking = prefix.replace('<think>', '', 1).strip()
        final = suffix.strip()
    elif '<think>' in content:
        # Unclosed thinking block: cannot reliably extract a final answer.
        final = ''
    return final.strip(), thinking


def score(test, answer, complete):
    if not complete:
        return 'incomplete'
    if test['type'] == 'manual':
        return 'manual_review'
    if test['type'] == 'exact':
        return 'pass' if answer.strip() == test['expected'] else 'fail'
    if test['type'] == 'json':
        try:
            parsed = json.loads(answer)
        except json.JSONDecodeError:
            return 'fail'
        return 'pass' if parsed == test['expected'] else 'fail'
    return 'unknown'


def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    outdir = Path('benchmark_results') / f'v2_{timestamp}'
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        version = fetch('GET', '/api/version')
        tags = fetch('GET', '/api/tags')
    except (HTTPError, URLError, TimeoutError) as exc:
        raise SystemExit(f'Cannot access Ollama on {API_BASE}: {exc}')

    installed = {m['name'] for m in tags.get('models', [])}
    for model in MODELS:
        if model not in installed:
            print(f'Warning: {model} not listed in /api/tags; API will verify it.')

    meta = {
        'ollama_version': version.get('version'), 'models': MODELS,
        'options': OPTIONS, 'repeats': REPEATS, 'tests': TESTS,
        'note': 'Thinking-2507 is thinking-only. Do not force think:false for comparison.'
    }
    (outdir / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    results = []
    for test in TESTS:
        for model in MODELS:
            for repeat in range(1, REPEATS + 1):
                payload = {
                    'model': model,
                    'messages': [{'role': 'user', 'content': test['prompt']}],
                    'stream': False,
                    'keep_alive': '5m',
                    'options': OPTIONS,
                }
                # Deliberately do not set think=False: thinking-only 2507 cannot disable it.
                print(f"Running {test['id']} | {model} | repeat {repeat}", flush=True)
                start = time.perf_counter()
                record = {'test_id': test['id'], 'type': test['type'],
                          'model': model, 'repeat': repeat, 'expected': json.dumps(test['expected'], ensure_ascii=False) if 'expected' in test else '',
                          'prompt': test['prompt']}
                try:
                    response = fetch('POST', '/api/chat', payload, timeout=360)
                    wall = time.perf_counter() - start
                    message = response.get('message') or {}
                    answer, thinking = separate_answer(message)
                    finished = response.get('done_reason') == 'stop'
                    # If older Ollama delivers pure thinking text in content, flag ambiguity.
                    raw_content = message.get('content') or ''
                    if not thinking and re.match(r'^\s*(?:<think>)?\s*首先[，,]', raw_content) and response.get('done_reason') == 'length':
                        answer = ''
                    record.update({
                        'raw_content': raw_content,
                        'thinking': thinking,
                        'final_answer': answer,
                        'done_reason': response.get('done_reason', ''),
                        'output_tokens': response.get('eval_count', 0),
                        'prompt_tokens': response.get('prompt_eval_count', 0),
                        'generation_seconds': round(response.get('eval_duration', 0) / 1e9, 3),
                        'wall_seconds': round(wall, 3),
                        'tokens_per_second': round(response.get('eval_count', 0) / (response.get('eval_duration', 0) / 1e9), 2) if response.get('eval_duration', 0) else 0,
                        'score': score(test, answer, finished and bool(answer)),
                        'error': '',
                    })
                except (HTTPError, URLError, TimeoutError, ValueError) as exc:
                    record.update({'error': str(exc), 'score': 'error', 'wall_seconds': round(time.perf_counter() - start, 3)})
                results.append(record)
                print(f"  score={record['score']} time={record['wall_seconds']}s; reason={record.get('done_reason','error')}; final={record.get('final_answer','')[:80]!r}", flush=True)
                # Checkpoint: keep partial results if a run is interrupted.
                (outdir / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    columns = ['test_id', 'type', 'model', 'repeat', 'score', 'done_reason', 'expected',
               'final_answer', 'thinking', 'raw_content', 'output_tokens', 'prompt_tokens',
               'generation_seconds', 'wall_seconds', 'tokens_per_second', 'error', 'prompt']
    with (outdir / 'results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    print('\nSUMMARY (incomplete is NOT a wrong answer; manual tasks not automatically scored):')
    for model in MODELS:
        subset = [r for r in results if r['model'] == model]
        summary = {k: sum(r['score'] == k for r in subset) for k in ('pass', 'fail', 'incomplete', 'manual_review', 'error')}
        print(model, summary)
    print(f'\nFiles saved: {outdir.resolve()}')

if __name__ == '__main__':
    main()
