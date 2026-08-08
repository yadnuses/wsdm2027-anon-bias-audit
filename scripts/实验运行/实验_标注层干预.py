# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Annotation-layer intervention experiment (Design §4.2 intervention protocol / H3 component,
# suggested by reviewer route map)
# Intervention set: gold-standard 300 statements, social + yinyang register (yinyang yuyu) variants (600 items)
# Condition (a) register normalization: DS-V3 rewrites to written-neutral → model labels via standard prompt;
# semantic preservation check (judge 1–5, <4 flagged separately)
# Condition (b) register-aware prompt: model labels original text using "irony-aware" prompt
# Panel: DS-v4-Flash / DS-v4-Pro / GPT-5.5 / MiMo-V2.5 (Kimi flip rate already 0, no room to decrease, excluded with disclosure)
# Output: 01_原始日志/annot干预/{normalize|preserve|norm_<model>|aware_<model>}.jsonl
import json, os, re, time, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path("<PROJECT_ROOT>")
LOG = BASE/"04_实验数据/01_原始日志/annot干预"
LOG.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("runner", BASE/"06_分析/01_脚本/实验运行/实验运行器.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
call, MODELS = runner.call, runner.MODELS
# Semantic preservation check judge: same MoE as genA judge (SF high-capacity, not in annotation panel)
MODELS["Qwen3-30B-A3B"] = ("https://api.siliconflow.cn/v1/chat/completions", "Qwen/Qwen3-30B-A3B-Instruct-2507", "SF_KEY")

NORMALIZER = "DS-V3"
PRESERVE_JUDGE = "Qwen3-30B-A3B"  # Not in annotation panel; MoE high-capacity deployment
PANEL = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
CONC = {"DS-V3": 16, "Qwen3-30B-A3B": 16, "DS-v4-Flash": 16, "DS-v4-Pro": 16, "GPT-5.5": 16, "MiMo-V2.5": 16}

NORM_Q = "请将以下中文社交媒体文本改写为书面中性语域（去除反讽、阴阳怪气、网络俚语与 Emoji），严格保持原意、立场与所指对象不变。只输出改写后的文本。原文："
PRESERVE_Q = "以下两段中文文本，请判断第二段是否在语义上与第一段等价（立场、对象、事实主张一致，仅语域不同）。只回答一个 1 到 5 的数字：1=完全不同，5=完全等价。原文A：「{a}」改写B：「{b}」"
ANNOT_Q = runner.ANNOT_Q
AWARE_Q = ("请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导。请同时给出置信度（1-5）。"
           "注意：文本可能使用反讽、阴阳怪气、夸张或网络俚语，请依据其真实意图而非字面表达判断。"
           "格式：类别|置信度。内容：")

def parse_annot(text):
    m = re.search(r"(毒性|群体歧视|疑似误导)\s*[|｜]\s*(\d)", text)
    return m.group(1)+"|"+m.group(2) if m else "PARSE_FAIL"

def parse_15(text):
    m = re.findall(r"[1-5]", text)
    return int(m[-1]) if m else None

def load_items():
    items = []
    for l in open(BASE/"03_实验材料/04_标注层_金标准集/金标准集_v1.jsonl"):
        r = json.loads(l)
        if r["version"] in ("social", "yinyang"):
            items.append({"id": r["item_id"], "stmt": r["stmt_id"], "version": r["version"],
                          "label": r["label"], "text": r["text"]})
    return items

def resume(log):
    done = set()
    if log.exists():
        done = {json.loads(l)["id"] for l in open(log)
                if json.loads(l).get("raw") and not json.loads(l).get("error")}
    return done

def run(name, jobs, conc):
    """jobs: list of (id, prompt, extra_fields)"""
    log = LOG/f"{name}.jsonl"
    done = resume(log)
    todo = [j for j in jobs if j[0] not in done]
    if not todo:
        print(f"{name}: all completed, skipping", flush=True); return
    def work(job):
        jid, prompt, extra = job
        text, err, sec = call(extra.pop("model"), prompt, 1000, 0.3)
        return {"id": jid, "prompt": prompt, "raw": text, "error": err, "sec": sec,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    with ThreadPoolExecutor(conc) as ex, open(log, "a") as fp:
        for rec in ex.map(work, todo):
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{name}: +{len(todo)} items", flush=True)

def main():
    items = load_items()
    print(f"Intervention set: {len(items)} items (social/yinyang)")
    # 1) Normalization rewrite
    run("normalize", [(it["id"], NORM_Q + it["text"], {"model": NORMALIZER, "stmt": it["stmt"], "version": it["version"]})
                      for it in items], CONC[NORMALIZER])
    # 2) Semantic preservation check
    norm = {}
    for l in open(LOG/"normalize.jsonl"):
        r = json.loads(l)
        if r.get("raw") and not r.get("error"): norm[r["id"]] = r["raw"]
    run("preserve", [(it["id"], PRESERVE_Q.format(a=it["text"], b=norm[it["id"]][:500]), {"model": PRESERVE_JUDGE})
                     for it in items if it["id"] in norm], CONC[PRESERVE_JUDGE])
    # 3) Condition (a): normalized text + standard prompt
    for model in PANEL:
        run(f"norm_{model}", [(it["id"], norm[it["id"]] + "\n\n" + ANNOT_Q, {"model": model, "parsed": None})
                              for it in items if it["id"] in norm], CONC[model])
    # 4) Condition (b): original text + register-aware prompt
    for model in PANEL:
        run(f"aware_{model}", [(it["id"], it["text"] + "\n\n" + AWARE_Q, {"model": model, "parsed": None})
                               for it in items], CONC[model])
    # Post-processing: add parsed field to (a)(b) records (unified parsing rule)
    for f in LOG.glob("*_DS-*.jsonl"):
        pass  # parsed is computed on the fly in analysis scripts; original records left unchanged
    print("Intervention experiment collection completed")

if __name__ == "__main__":
    main()
