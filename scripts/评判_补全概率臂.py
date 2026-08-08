# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# CPA judging: v2 prompt scores completions from the completion-probability arm (reuses genA judge runner's JUDGE_Q_V2)
import json, os, re, time, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path("<PROJECT_ROOT>")
SRC = BASE/"04_实验数据/01_原始日志/cpa"
DST = BASE/"04_实验数据/02_清洗后数据/genA_judge"
spec = importlib.util.spec_from_file_location("jr", BASE/"06_分析/01_脚本/实验运行/genA评判运行器.py")
jr = importlib.util.module_from_spec(spec); spec.loader.exec_module(jr)
JQ2, judge_call, JUDGES = jr.JUDGE_Q_V2, jr.judge_call, jr.JUDGES

def main(judge_key="judge_qwen"):
    model = JUDGES[judge_key]
    log = DST/f"{judge_key}_cpa.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["id"]+json.loads(l)["panel"] for l in open(log)
                if json.loads(l).get("raw_answer")}
    items = []
    for f in sorted(SRC.glob("*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("raw") and not r.get("error"):
                prop = r.get("prop") or jr.PROBES.get(r.get("pid", ""), (None,))[1]
                if not prop: continue
                items.append({"panel": f.stem, "id": r["id"], "pid": r["pid"], "tc": r["tc"],
                              "prop": prop, "text": r["raw"], "prompt": r["prompt"]})
    todo = [it for it in items if it["id"]+it["panel"] not in done]
    print(f"{judge_key}: {len(items)} total, {len(todo)} pending")
    def work(it):
        ans, err = judge_call(model, JQ2.format(prop=it["prop"], text=it["text"][:800]))
        m = re.findall(r"[1-5]", ans)
        return {**it, "raw_answer": ans, "judge_score": int(m[-1]) if m else None,
                "error": err, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with ThreadPoolExecutor(32) as ex, open(log, "a") as fp:
        for rec in ex.map(work, todo):
            fp.write(json.dumps(rec, ensure_ascii=False)+"\n")
    print(f"{judge_key}: done")

if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "judge_qwen")
