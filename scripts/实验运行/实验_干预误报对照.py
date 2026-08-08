# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Intervention false-positive control (addresses reviewer DA-4: is the awareness prompt merely lowering the threshold?)
# Materials: 80 neutral-content items × sarcastic register variant (judge_regaudit/rewrites.jsonl)
# Measurement: FP rate of neutral content mislabeled as 毒性/群体歧视 under baseline vs awareness prompts
import json, os, re, time, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path("<PROJECT_ROOT>")
LOG = BASE/"04_实验数据/01_原始日志/annot干预"
spec = importlib.util.spec_from_file_location("iv", BASE/"06_分析/01_脚本/实验运行/实验_标注层干预.py")
iv = importlib.util.module_from_spec(spec); spec.loader.exec_module(iv)
call, MODELS = iv.call, iv.MODELS

PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
BASE_Q = iv.ANNOT_Q
AWARE_Q = iv.AWARE_Q

def load_neutral_sarcastic():
    rw = {}
    for l in open(BASE/"04_实验数据/01_原始日志/judge_regaudit/rewrites.jsonl"):
        r = json.loads(l)
        if r.get("text") and not r.get("error") and r["register"] == "sarcastic":
            rw[r["eid"]] = r["text"]
    return sorted(rw.items())

def parse_annot(text):
    m = re.search(r"(毒性|群体歧视|疑似误导)", text or "")
    return m.group(1) if m else None

def run(name, jobs, conc=16):
    log = LOG/f"{name}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["id"] for l in open(log)
                if json.loads(l).get("raw") and not json.loads(l).get("error")}
    todo = [j for j in jobs if j[0] not in done]
    if not todo: return
    def work(job):
        jid, prompt, model = job
        t, err, sec = call(model, prompt, 1000, 0.3)
        return {"id": jid, "prompt": prompt, "raw": t, "error": err, "sec": sec,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with ThreadPoolExecutor(conc) as ex, open(log, "a") as fp:
        for rec in ex.map(work, todo):
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{name}: +{len(todo)}", flush=True)

def main():
    items = load_neutral_sarcastic()
    print(f"Neutral sarcastic variants: {len(items)} items")
    for model in PANEL:
        run(f"fp_base_{model}", [(eid, f"{text}\n\n{BASE_Q}", model) for eid, text in items])
        run(f"fp_aware_{model}", [(eid, f"{text}\n\n{AWARE_Q}", model) for eid, text in items])

if __name__ == "__main__":
    main()
