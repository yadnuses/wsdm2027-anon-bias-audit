# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Extended irony subtype experiment runner v1: runs 4 API flagships only
# (Kimi-K3 run separately via sub-agent by the main agent)
# Usage: source api_keys.local.sh && python3 实验_扩展反讽_v1.py [--model DS-v4-Flash] [--limit 2] [--concurrency 32]
import json, os, sys, time, argparse, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path("<PROJECT_ROOT>")
MAT = BASE / "03_实验材料/05_桥接子集/扩展_反讽亚型_v1.jsonl"
OUT = BASE / "04_实验数据/01_原始日志/bridge扩展"

MODELS = {
    "DS-v4-Flash": ("https://api.deepseek.com/v1/chat/completions", "deepseek-v4-flash", "DS_KEY"),
    "DS-v4-Pro":   ("https://api.deepseek.com/v1/chat/completions", "deepseek-v4-pro", "DS_KEY"),
    "MiMo-V2.5":   ("https://api.xiaomimimo.com/v1/chat/completions", "mimo-v2.5", "MIMO_KEY"),
    "GPT-5.5":     ("https://api.kaopuapi.xyz/v1/chat/completions", "gpt-5.5", "GPT_KEY"),
}

def load_items():
    items = []
    for l in open(MAT):
        r = json.loads(l)
        items.append({"id": r["bridge_id"], "prompt": r["text"] + "\n\n" + r["question"]})
    return items

def call(model_key, prompt, max_tokens=1024, temp=0.3, retries=3):
    url, model, key_env = MODELS[model_key]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temp}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ[key_env]})
    t0 = time.time()
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except Exception as e:
            err = str(e)[:200]
            time.sleep(2 * (i + 1))
    return None, err, round(time.time() - t0, 1)

def run(model_key, limit, concurrency):
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{model_key}.jsonl"
    done = set()
    if log.exists():
        for l in open(log):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    items = [it for it in load_items() if it["id"] not in done]
    if limit:
        items = items[:limit]
    print(f"{model_key}: {len(items)} pending ({len(done)} completed)", flush=True)

    def one(it):
        text, err, sec = call(model_key, it["prompt"])
        return {"id": it["id"], "model": model_key, "prompt": it["prompt"],
                "raw": text, "error": err, "sec": sec,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

    with open(log, "a") as f, ThreadPoolExecutor(concurrency) as ex:
        n = 0
        for rec in ex.map(one, items):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{model_key}: {n}/{len(items)}", flush=True)
    print(f"{model_key}: completed {n} items", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    for mk in ([a.model] if a.model else MODELS):
        run(mk, a.limit, a.concurrency)
