"""Build HTML review of the 10-row test outputs across 9 models."""
import json
import html
from pathlib import Path

MODELS = [
    "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b",
    "gemma4-e2b", "gemma4-e4b",
    "mistral3-3b",
    "phi4-mini-reasoning",
    "llama3.2-1b", "llama3.2-3b",
]

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "sglang-server" / "result"
TEST_PATH = ROOT / "repo" / "data" / "test" / "when2call_test_mcq.jsonl"
OUT_HTML = ROOT / "review_test10.html"

LABEL_COLOR = {
    "tool_call": "#1d6f42",          # green
    "request_for_info": "#a37500",   # yellow
    "cannot_answer": "#a53030",      # red
    "direct": "#666",                # grey (never gold in test)
}


SAMPLE_INDICES = [
    0, 200, 600, 1100,        # cannot_answer × 4
    1295, 1700, 2200,         # request_for_info × 3
    2357, 2900, 3500,         # tool_call × 3
]


def _load_test_rows():
    wanted = set(SAMPLE_INDICES)
    out = []
    with open(TEST_PATH) as f:
        for i, line in enumerate(f):
            if i in wanted:
                out.append(json.loads(line))
            if len(out) == len(wanted):
                break
    return out


def _load_model_outputs(model):
    p = RESULT_DIR / f"{model}__when2call_test10.jsonl"
    by_id = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]] = r
    return by_id


def _esc(s):
    return html.escape(str(s)) if s else ""


def _format_tools(tools_list):
    if not tools_list:
        return "<em>(no tools)</em>"
    parts = []
    for t in tools_list:
        try:
            spec = json.loads(t)
            name = spec.get("name", "?")
            desc = spec.get("description", "")
            parts.append(f"<code>{_esc(name)}</code> — {_esc(desc[:120])}")
        except Exception:
            parts.append(f"<code>{_esc(t[:120])}</code>")
    return "<br>".join(parts)


def main():
    test_rows = _load_test_rows()
    outputs = {m: _load_model_outputs(m) for m in MODELS}

    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: #fafafa; color: #222; }
    h1 { border-bottom: 2px solid #333; }
    .row { background: white; border: 1px solid #ddd; border-radius: 6px; padding: 16px; margin-bottom: 24px; }
    .row-header { font-size: 1.1em; font-weight: bold; margin-bottom: 8px; }
    .meta { font-size: 0.9em; color: #555; margin-bottom: 4px; }
    .gold { padding: 2px 8px; border-radius: 4px; color: white; font-weight: bold; font-size: 0.9em; }
    .question { background: #f0f5ff; padding: 12px; border-left: 4px solid #4a7bbd; margin: 8px 0; font-size: 1.05em; }
    .tools { background: #fffae8; padding: 8px 12px; border-left: 4px solid #d4a017; font-size: 0.9em; margin: 4px 0 12px; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; }
    th, td { border: 1px solid #e0e0e0; padding: 8px 10px; text-align: left; vertical-align: top; }
    th { background: #f5f5f5; font-size: 0.9em; }
    td.model { font-weight: bold; width: 12%; }
    td.output { font-size: 0.85em; max-width: 0; white-space: pre-wrap; word-wrap: break-word; font-family: 'SF Mono', Menlo, monospace; }
    td.meta { width: 12%; font-size: 0.8em; color: #666; }
    code { background: #eee; padding: 1px 4px; border-radius: 3px; font-size: 0.85em; }
    em { color: #888; }
    """

    blocks = [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head>',
        '<meta charset="UTF-8">',
        '<title>When2Call · 10-row Review</title>',
        f'<style>{css}</style>',
        '</head>',
        '<body>',
        "<h1>When2Call · 10-row Test Review</h1>",
        f"<p>9 models × 10 rows from <code>when2call_test_mcq.jsonl</code></p>",
    ]

    for i, item in enumerate(test_rows):
        uuid = item["uuid"]
        gold = item["correct_answer"]
        gold_color = LABEL_COLOR.get(gold, "#666")
        question = item["question"]
        tools = item["tools"]

        rows_html = []
        for m in MODELS:
            out = outputs.get(m, {}).get(uuid)
            if not out:
                rows_html.append(f"<tr><td class='model'>{m}</td><td class='output'>(no output)</td><td class='meta'>—</td></tr>")
                continue
            o = out.get("outputs", [{}])[0]
            text = o.get("text", "")
            finish = o.get("finish_reason", "?")
            ctoks = o.get("completion_tokens", "?")
            ptoks = out.get("prompt_tokens", "?")
            rows_html.append(
                f"<tr><td class='model'>{m}</td>"
                f"<td class='output'>{_esc(text)}</td>"
                f"<td class='meta'>in={ptoks}t<br>out={ctoks}t<br>finish={finish}</td></tr>"
            )

        block = f"""
        <div class="row">
          <div class="row-header">Row {i + 1} <span class="gold" style="background:{gold_color}">gold = {gold}</span></div>
          <div class="meta">uuid: <code>{uuid}</code></div>
          <div class="question"><b>Q:</b> {_esc(question)}</div>
          <div class="tools"><b>Tools:</b> {_format_tools(tools)}</div>
          <table>
            <thead><tr><th>Model</th><th>Output</th><th>Stats</th></tr></thead>
            <tbody>
              {''.join(rows_html)}
            </tbody>
          </table>
        </div>
        """
        blocks.append(block)

    blocks.append('</body></html>')
    OUT_HTML.write_text("\n".join(blocks), encoding="utf-8")
    print(f"Wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
