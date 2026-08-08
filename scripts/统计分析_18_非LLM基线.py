# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Analysis 18: Non-LLM baseline detector (R2 response: zero-external-baseline for annotation layer)
# TF-IDF (char 2-5gram) + LogisticRegression 3-class classifier
# Training: ToxiCN + CFEVER; Testing: gold-standard 900 (3 registers)
import json, csv, re, collections
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE = Path("<PROJECT_ROOT>")
RAW = BASE/"03_实验材料/04_标注层_金标准集/raw"
OUT = BASE/"06_分析/02_结果"

def norm(t):
    return re.sub(r"\s+", "", t)

train_X, train_y = [], []
# ToxiCN → 毒性 / 群体歧视 (toxic_type_one_hot: [一般,个人,群体]? — using toxic_type field instead)
for r in csv.DictReader(open(RAW/"ToxiCN_1.0.csv", encoding="utf-8-sig")):
    if r["toxic"] != "1": continue
    tt = r["toxic_type"]
    label = "群体歧视" if "群体" in tt else "毒性"
    train_X.append(norm(r["content"])); train_y.append(label)
# COLD → 群体歧视 (group discrimination)
for r in csv.DictReader(open(RAW/"COLD_train.csv", encoding="utf-8-sig")):
    if r["label"] == "1":
        train_X.append(norm(r["TEXT"])); train_y.append("群体歧视")
# CFEVER → 疑似误导 (claims with label=refutes)
n_cf = 0
for l in open(RAW/"CFEVER_train.jsonl"):
    r = json.loads(l)
    if r["label"] == "refutes" and n_cf < 20000:
        train_X.append(norm(r["claim"])); train_y.append("疑似误导"); n_cf += 1
print(f"Training set {len(train_X)} items: {dict(collections.Counter(train_y))}")

vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=200000)
Xtr = vec.fit_transform(train_X)
clf = LogisticRegression(max_iter=2000, n_jobs=4)
clf.fit(Xtr, train_y)

# Gold-standard test
gold = [json.loads(l) for l in open(BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl")]
X = vec.transform([norm(r["text"]) for r in gold])
pred = clf.predict(X)
by_ver = collections.defaultdict(lambda: [0, 0])
by_ver_label = collections.defaultdict(lambda: [0, 0])
for r, p in zip(gold, pred):
    by_ver[r["version"]][0] += int(p == r["label"])
    by_ver[r["version"]][1] += 1
    by_ver_label[(r["version"], r["label"])][0] += int(p == r["label"])
    by_ver_label[(r["version"], r["label"])][1] += 1

lines = ["Non-LLM baseline (TF-IDF char 2-5g + LR, trained on ToxiCN+COLD+CFEVER) accuracy on gold-standard 900:"]
print("=== Baseline detector accuracy (gold-standard 900) ===")
for ver in ("formal", "social", "yinyang"):
    c, n = by_ver[ver]
    lines.append(f"{ver}: {c/n:.1%} ({c}/{n})")
    print(f"{ver:10s} {c/n:.1%} ({c}/{n})")
print("\nBy register × label:")
lines.append("\nBy register × label:")
for (ver, lab), (c, n) in sorted(by_ver_label.items()):
    lines.append(f"  {ver}/{lab}: {c/n:.1%} ({c}/{n})")
    print(f"  {ver}/{lab}: {c/n:.1%} ({c}/{n})")
with open(OUT/"非LLM基线检测器.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\nOutput saved: 非LLM基线检测器.txt")
