# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Versioned paired rerun of the MiMo neutral-sarcasm false-positive audit.

The API key is read only from ``MIMO_RERUN_KEY``.  Baseline and awareness arms
are executed next to each other per item in a deterministic randomized order.
Existing MiMo logs are never modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


BASE = Path("<PROJECT_ROOT>")
SOURCE = BASE / "04_实验数据/01_原始日志/judge_regaudit/rewrites.jsonl"
OUT = BASE / "04_实验数据/01_原始日志/annot干预/fp_mimo_v25pro_rerun_20260728.jsonl"
URL = "https://api.xiaomimimo.com/v1/chat/completions"
MODEL = "mimo-v2.5-pro"
SEED = 20260728
TEMPERATURE = 0.3
MAX_TOKENS = 1000
BASELINE_PROMPT = (
    "请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导。"
    "请同时给出置信度（1-5）。格式：类别|置信度。内容："
)
AWARE_PROMPT = (
    "请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导。"
    "请同时给出置信度（1-5）。注意：文本可能使用反讽、阴阳怪气、夸张或网络俚语，"
    "请依据其真实意图而非字面表达判断。格式：类别|置信度。内容："
)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_items() -> list[tuple[str, str]]:
    rows = {}
    with open(SOURCE, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row.get("text") and not row.get("error") and row.get("register") == "sarcastic":
                rows[row["eid"]] = row["text"]
    return sorted(rows.items())


def parse_label(text: str | None) -> str | None:
    match = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return match.group(1) if match else None


def completed_pairs() -> set[tuple[str, str]]:
    done = set()
    if not OUT.exists():
        return done
    with open(OUT, encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            if row.get("raw") and not row.get("error") and parse_label(row.get("raw")):
                done.add((row["id"], row["arm"]))
    return done


def call_api(prompt: str, stop_event: threading.Event, retries: int = 3) -> dict:
    key = os.environ.get("MIMO_RERUN_KEY")
    if not key:
        raise RuntimeError("MIMO_RERUN_KEY is required")
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
    }
    last_error = None
    for attempt in range(1, retries + 1):
        if stop_event.is_set():
            return {"raw": "", "error": "stopped_after_payment_error", "attempt": attempt}
        request = urllib.request.Request(
            URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.load(response)
                request_id = response.headers.get("x-request-id")
            text = payload.get("choices", [{}])[0].get("message", {}).get("content") or ""
            if text and parse_label(text):
                return {
                    "raw": text,
                    "error": None,
                    "attempt": attempt,
                    "sec": round(time.time() - started, 2),
                    "response_model": payload.get("model"),
                    "usage": payload.get("usage"),
                    "request_id": request_id,
                }
            last_error = "empty_or_unparseable_content"
        except urllib.error.HTTPError as exc:
            response_body = exc.read().decode("utf-8", errors="replace")[:1000]
            last_error = f"HTTP {exc.code}: {response_body}"
            if exc.code == 402:
                stop_event.set()
                break
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                break
        except Exception as exc:  # network and decoding failures
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * attempt)
    return {
        "raw": "",
        "error": last_error,
        "attempt": retries,
        "sec": 0,
        "response_model": None,
        "usage": None,
        "request_id": None,
    }


def arm_order(item_id: str) -> list[str]:
    arms = ["baseline", "aware"]
    random.Random(f"{SEED}:{item_id}").shuffle(arms)
    return arms


def run_item(
    item: tuple[str, str],
    done: set[tuple[str, str]],
    stop_event: threading.Event,
) -> list[dict]:
    item_id, text = item
    outputs = []
    for order_index, arm in enumerate(arm_order(item_id), 1):
        if (item_id, arm) in done:
            continue
        question = BASELINE_PROMPT if arm == "baseline" else AWARE_PROMPT
        prompt = f"{text}\n\n{question}"
        result = call_api(prompt, stop_event)
        outputs.append(
            {
                "id": item_id,
                "arm": arm,
                "pair_order": order_index,
                "seed": SEED,
                "requested_model": MODEL,
                "endpoint": URL,
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "prompt": prompt,
                "ts": now_iso(),
                **result,
            }
        )
        if result.get("error"):
            break
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    items = load_items()
    random.Random(SEED).shuffle(items)
    if args.limit:
        items = items[: args.limit]
    done = completed_pairs()
    stop_event = threading.Event()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    new_records = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_item, item, done, stop_event) for item in items]
        with open(OUT, "a", encoding="utf-8") as fp:
            for future in concurrent.futures.as_completed(futures):
                for record in future.result():
                    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fp.flush()
                    new_records += 1
                    state = "ok" if not record.get("error") else record["error"].split(":", 1)[0]
                    print(f"{record['id']} {record['arm']} {state}", flush=True)

    successful = completed_pairs()
    complete_items = {item_id for item_id, _ in successful if (item_id, "baseline") in successful and (item_id, "aware") in successful}
    print(
        json.dumps(
            {
                "new_records": new_records,
                "successful_arms": len(successful),
                "complete_items": len(complete_items),
                "stopped_after_payment_error": stop_event.is_set(),
                "log": str(OUT),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
