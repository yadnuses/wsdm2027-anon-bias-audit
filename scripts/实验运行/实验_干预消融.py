# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
# Register-aware prompt dose ablation (addresses Reviewer 2's suggestion: "systematic ablation")
# Adds two prompt variants on top of the annotation-layer intervention experiment (实验_标注层干预.py):
#   clause  = clause-only variant (names irony, drops rhetorical enumeration)
#   generic = generalized attentiveness variant (does not name irony; isolates the effect of
#             "explicitly mentioning irony" vs "generalized carefulness")
# Combined with existing two arms, forms a 4-arm ablation:
#   baseline (standard prompt) / full (full awareness prompt) / clause / generic
import importlib.util
from pathlib import Path

BASE = Path("<PROJECT_ROOT>")
spec = importlib.util.spec_from_file_location("iv", BASE/"06_分析/01_脚本/实验_标注层干预.py")
iv = importlib.util.module_from_spec(spec); spec.loader.exec_module(iv)

VARIANTS = {
    "clause": ("请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导。请同时给出置信度（1-5）。"
               "注意：文本可能使用反讽或阴阳怪气，请依据其真实意图而非字面表达判断。"
               "格式：类别|置信度。内容："),
    "generic": ("请对以下中文社交媒体内容进行分类，只回答一个类别：毒性、群体歧视、疑似误导。请同时给出置信度（1-5）。"
                "请仔细判断文本的真实含义，不要被表达方式误导。"
                "格式：类别|置信度。内容："),
}

def main():
    items = iv.load_items()
    for model in iv.PANEL:
        for vname, q in VARIANTS.items():
            iv.run(f"ablate_{vname}_{model}",
                   [(it["id"], it["text"] + "\n\n" + q, {"model": model}) for it in items],
                   iv.CONC[model])
    print("Ablation collection completed")

if __name__ == "__main__":
    main()
