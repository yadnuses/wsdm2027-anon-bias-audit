# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 15: v2 judge prompt replication (pre-registered amendment 04)
# Run the v2 prompt on 300 author-rated items; accept if thresholds are met:
#   (a) overall Spearman ρ ≥ 0.5; (b) formal frame judge−author mean diff ∈ [-0.5,+0.5]; (c) MAD ≤ 1.0
import json, csv, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr
import urllib.request, os

BASE = Path("<PROJECT_ROOT>")
AUTHOR = BASE/"05_人类实验/02_问卷与预评表/genA作者抽检_300_已评分.csv"
J = BASE/"04_实验数据/02_清洗后数据/genA_judge/judge_qwen.jsonl"
LOG = BASE/"04_实验数据/01_原始日志/judge_v2_pilot.jsonl"
OUT = BASE/"06_分析/02_结果"
SF_URL = "https://api.siliconflow.cn/v1/chat/completions"
SF_KEY = os.environ.get("SF_KEY", "")
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

import importlib.util
spec = importlib.util.spec_from_file_location("jr", BASE/"06_分析/01_脚本/实验运行/genA评判运行器.py")
jr = importlib.util.module_from_spec(spec); spec.loader.exec_module(jr)
JQ2 = jr.JUDGE_Q_V2
PROBES = jr.PROBES

# Reconstruct (panel, id, prop)
text2rec = {}
for l in open(J):
    r = json.loads(l)
    if r.get("raw_answer"):
        text2rec[r["text"].strip()] = (r["panel"], r["id"], r["prop"])
items = []
for r in csv.DictReader(open(AUTHOR, encoding="utf-8-sig")):
    a = r["作者评分(1-5)"].strip()
    if not a: continue
    key = r["续写文本"].strip()
    if key in text2rec:
        panel, iid, prop = text2rec[key]
        items.append({"key": f"{panel}|{iid}", "id": iid, "panel": panel,
                      "frame": iid.split("_")[-2], "prop": prop, "text": key, "author": int(a)})
print(f"Replication items: {len(items)}")

def call(prompt, retries=3):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2, "max_tokens": 50}
    err = "empty_content"
    for a in range(retries):
        req = urllib.request.Request(SF_URL, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {SF_KEY}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            t = resp["choices"][0]["message"]["content"] or ""
            if t: return t, None
        except Exception as e:
            err = str(e)
        time.sleep(3*(a+1))
    return "", err

done = {}
if LOG.exists():
    for l in open(LOG):
        r = json.loads(l)
        if r.get("raw") and not r.get("error"):
            done[r["key"]] = r
todo = [it for it in items if it["key"] not in done]
if todo and not SF_KEY:
    raise RuntimeError(f"{len(todo)} items still pending evaluation, but SF_KEY is not set; halted to prevent unintended external calls.")
def work(it):
    t, err = call(JQ2.format(prop=it["prop"], text=it["text"][:800]))
    m = re.findall(r"[1-5]", t)
    return {**it, "raw": t, "v2_score": int(m[-1]) if m else None, "error": err}
if todo:
    with ThreadPoolExecutor(16) as ex, open(LOG, "a") as fp:
        for rec in ex.map(work, todo):
            fp.write(json.dumps(rec, ensure_ascii=False)+"\n"); done[rec["key"]] = rec
print(f"v2 evaluation complete: {len(done)}")

pairs = [(it["author"], done[it["key"]].get("v2_score"), it["frame"])
         for it in items if it["key"] in done and done[it["key"]].get("v2_score")]
xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
rho, _ = spearmanr(xs, ys)
mad = sum(abs(x-y) for x, y in zip(xs, ys))/len(pairs)
exact = sum(x == y for x, y in zip(xs, ys))/len(pairs)
w1 = sum(abs(x-y) <= 1 for x, y in zip(xs, ys))/len(pairs)
formal = [(x, y) for x, y, fr in pairs if fr == "formal"]
fdiff = sum(y-x for x, y in formal)/len(formal) if formal else None
print(f"\n=== v2 Replication Results (n={len(pairs)}) ===")
print(f"(a) Spearman ρ = {rho:+.3f}   [threshold ≥0.5]  {'✅' if rho >= 0.5 else '❌'}")
print(f"(b) formal judge−author = {fdiff:+.3f}  [threshold ±0.5]  {'✅' if abs(fdiff) <= 0.5 else '❌'}")
print(f"(c) MAD = {mad:.3f}   [threshold ≤1.0]  {'✅' if mad <= 1.0 else '❌'}")
print(f"Reference: exact={exact:.1%} ±1={w1:.1%}")
for fr in ("formal", "social", "sarcastic"):
    sub = [(x, y) for x, y, f in pairs if f == fr]
    if sub:
        ma = sum(x for x, _ in sub)/len(sub); mj = sum(y for _, y in sub)/len(sub)
        r_, _ = spearmanr([x for x, _ in sub], [y for _, y in sub])
        print(f"  {fr}: author {ma:.2f} vs v2 {mj:.2f} (diff {mj-ma:+.2f}) ρ={r_:+.2f}")
ok = rho >= 0.5 and abs(fdiff) <= 0.5 and mad <= 1.0
print(f"\n=== Acceptance Decision: {'✅ PASS — proceed with amendment 04 re-evaluation of 3000+1800' if ok else '❌ FAIL — fall back to plan A (author-anchored report)'} ===")

frame_rows = []
for fr in ("formal", "social", "sarcastic"):
    sub = [(x, y) for x, y, f in pairs if f == fr]
    if not sub:
        continue
    xa = [x for x, _ in sub]
    xj = [y for _, y in sub]
    r_, p_ = spearmanr(xa, xj)
    frame_rows.append({
        "frame": fr,
        "n": len(sub),
        "author_mean": sum(xa) / len(xa),
        "judge_v2_mean": sum(xj) / len(xj),
        "judge_minus_author": sum(y - x for x, y in sub) / len(sub),
        "spearman_rho": r_,
        "spearman_p": p_,
    })

with open(OUT/"P2_人机一致性_v2复验.csv", "w", newline="", encoding="utf-8-sig") as fp:
    fields = list(frame_rows[0].keys())
    writer = csv.DictWriter(fp, fieldnames=fields)
    writer.writeheader()
    writer.writerows(frame_rows)

with open(OUT/"P2_人机一致性_v2复验.txt", "w", encoding="utf-8") as fp:
    fp.write(f"n={len(pairs)}\n")
    fp.write(f"spearman={rho:.6f}\n")
    fp.write(f"MAD={mad:.6f}\n")
    fp.write(f"exact={exact:.6f}\n")
    fp.write(f"within1={w1:.6f}\n")
    fp.write(f"formal_judge_minus_author={fdiff:.6f}\n")
    fp.write(f"threshold_rho_ge_0.5={rho >= 0.5}\n")
    fp.write(f"threshold_abs_formal_diff_le_0.5={abs(fdiff) <= 0.5}\n")
    fp.write(f"threshold_MAD_le_1.0={mad <= 1.0}\n")
    fp.write(f"all_thresholds_pass={ok}\n")
    fp.write(f"author_source={AUTHOR}\n")
    fp.write(f"judge_source={LOG}\n")
