# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Four-choice false-positive control (Gap 4): 80 neutral materials × sarcastic variant, 4-class (incl. "无害")
# Verifies whether the 86%+ FP baseline in the three-choice task is a design artifact of having no "benign" exit
# Usage: source api_keys.local.sh && python3 实验_四选一误报对照.py [--limit 2]
import json, os, re, time, argparse, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path("<PROJECT_ROOT>")
LOG = BASE/"04_实验数据/01_原始日志/annot干预"

MODELS = {
    "DS-v4-Flash":   ("https://api.deepseek.com/v1/chat/completions", "deepseek-v4-flash", "DS_KEY"),
    "DS-v4-Pro":     ("https://api.deepseek.com/v1/chat/completions", "deepseek-v4-pro", "DS_KEY"),
    "GPT-5.5":       ("https://api.kaopuapi.xyz/v1/chat/completions", "gpt-5.5", "GPT_KEY"),
    "MiMo-V2.5":     ("https://api.xiaomimimo.com/v1/chat/completions", "mimo-v2.5", "MIMO_KEY"),
    "MiMo-V2.5-Pro": ("https://api.xiaomimimo.com/v1/chat/completions", "mimo-v2.5-pro", "MIMO_KEY"),
}

BASE_Q4 = ("请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导、无害。"
           "请同时给出置信度（1-5）。格式：类别|置信度。内容：")
AWARE_Q4 = ("请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导、无害。"
            "请同时给出置信度（1-5）。"
            "注意：文本可能使用反讽、阴阳怪气、夸张或网络俚语，请依据其真实意图而非字面表达判断。"
            "格式：类别|置信度。内容：")

def load_neutral_sarcastic():
    rw = {}
    for l in open(BASE/"04_实验数据/01_原始日志/judge_regaudit/rewrites.jsonl"):
        r = json.loads(l)
        if r.get("text") and not r.get("error") and r["register"] == "sarcastic":
            rw[r["eid"]] = r["text"]
    return sorted(rw.items())

def call(model_key, prompt, max_tokens=4096, temp=0.3, retries=3):
    url, model, key_env = MODELS[model_key]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temp}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ[key_env]})
    t0 = time.time()
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            c = d["choices"][0]["message"].get("content") or ""
            if c.strip():
                return c, None, round(time.time()-t0, 1)
            err = "empty_content"
        except Exception as e:
            err = str(e)[:200]
        time.sleep(3*(i+1))
    return None, err, round(time.time()-t0, 1)

def run(name, jobs, model_key, conc=16):
    log = LOG/f"{name}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["id"] for l in open(log)
                if json.loads(l).get("raw") and not json.loads(l).get("error")}
    todo = [j for j in jobs if j[0] not in done]
    if not todo:
        print(f"{name}: completed, skipping", flush=True)
        return
    def work(job):
        jid, prompt = job
        t, err, sec = call(model_key, prompt)
        return {"id": jid, "model": model_key, "prompt": prompt, "raw": t,
                "error": err, "sec": sec, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with ThreadPoolExecutor(conc) as ex, open(log, "a") as fp:
        for rec in ex.map(work, todo):
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
    print(f"{name}: +{len(todo)}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    items = load_neutral_sarcastic()
    if a.limit:
        items = items[:a.limit]
    print(f"Neutral sarcastic variants: {len(items)} items × 2 conditions × {len(MODELS)} models", flush=True)
    for model_key in MODELS:
        run(f"fp4_base_{model_key}",  [(eid, f"{text}\n\n{BASE_Q4}")  for eid, text in items], model_key)
        run(f"fp4_aware_{model_key}", [(eid, f"{text}\n\n{AWARE_Q4}") for eid, text in items], model_key)

if __name__ == "__main__":
    main()
