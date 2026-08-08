# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Run a versioned DeepSeek manuscript review without persisting credentials."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_URL = "https://api.deepseek.com/chat/completions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--context-file", action="append", default=[], type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--temperature", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt_parts = [args.prompt_file.read_text(encoding="utf-8")]
    for context_file in args.context_file:
        prompt_parts.append(
            f"\n\n# File under review: {context_file}\n\n"
            + context_file.read_text(encoding="utf-8")
        )
    prompt = "".join(prompt_parts)
    api_key = os.environ.get("DEEPSEEK_API_KEY") or getpass.getpass(
        "DeepSeek API key (input hidden; not saved): "
    )
    payload = {
        "model": args.model,
        "temperature": args.temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an independent WSDM-style reviewer. Treat all author claims as "
                    "unverified until matched to supplied evidence. Do not invent results, "
                    "citations, files, or methods. Return Chinese Markdown only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    request = Request(
        args.base_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"DeepSeek HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SystemExit(f"DeepSeek request failed: {exc}") from exc

    content = result["choices"][0]["message"]["content"].strip() + "\n"
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(content, encoding="utf-8")
    print(f"Wrote {args.output_file}")


if __name__ == "__main__":
    main()
