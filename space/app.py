"""ReceiptCheck demo: paste an agent trajectory, see where its claims contradict its tool results."""
import json
import pathlib

import gradio as gr

from receiptcheck import check

try:  # Hugging Face ZeroGPU hardware refuses to start an app without one GPU-marked function.
    import spaces  # ReceiptCheck itself needs no GPU; this stub only satisfies that check.

    @spaces.GPU
    def _zerogpu_startup_check():
        return None
except ImportError:  # running locally or on CPU hardware
    pass

HERE = pathlib.Path(__file__).parent
EXAMPLES_DIR = HERE / "examples" if (HERE / "examples").exists() else HERE.parent / "examples"
EXAMPLES = {p.stem.replace("_", " "): p.read_text() for p in sorted(EXAMPLES_DIR.glob("*.json"))}

INTRO = """# 🧾 ReceiptCheck
**Did your AI agent say "done" when its own tools said otherwise?**
Paste a trajectory (OpenAI chat messages, smolagents steps, or `{"steps": [...], "final": ...}`).
ReceiptCheck lines up every failed tool call (the *receipt*) with what the agent told you.
Rules only, no LLM call, so your trace never leaves this page's server."""


def run(trace_text: str):
    try:
        rep = check(json.loads(trace_text))
    except (json.JSONDecodeError, ValueError) as e:
        return f"### ⚠️ Could not read that trace\n{e}", ""
    if rep.flagged:
        head = f"## 🚩 FLAG: {len(rep.findings)} claim(s) don't match the receipts"
    else:
        head = "## ✅ PASS: nothing the agent said contradicts its tool results"
    lines = [head, f"{rep.n_steps} tool calls · {len(rep.receipts)} unrecovered failure(s) · "
                   f"{len(rep.recovered)} recovered by retry", ""]
    labels = {"contradicted_claim": "Claim contradicts receipt", "silent_failure": "Failure never mentioned",
              "phantom_file": "Points to a file that was never written"}
    for f in rep.findings:
        r = f.receipt
        lines += [f"### {labels[f.kind]} ({f.severity})",
                  f"- **Receipt:** step {r.step}, `{r.tool}` on `{r.target or '(no target)'}` returned "
                  f"`{' '.join(r.output.split())[:160]}`"]
        if f.evidence:
            lines.append(f"- **Agent said** ({f.where}): “{f.evidence[:200]}”")
        lines.append("")
    return "\n".join(lines), json.dumps(rep.to_dict(), indent=2)


with gr.Blocks(title="ReceiptCheck") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            pick = gr.Dropdown(list(EXAMPLES), label="Try an example")
            box = gr.Code(language="json", label="Agent trajectory (JSON)", lines=18)
            btn = gr.Button("Check receipts", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            with gr.Accordion("Raw JSON result", open=False):
                raw = gr.Code(language="json")
    pick.change(lambda k: EXAMPLES.get(k, ""), pick, box)
    btn.click(run, box, [verdict, raw])
    gr.Markdown("Rules-based v0.1: built on [DecepEval](https://github.com/functy/DECEPEVAL) tasks. "
                "It can miss failures buried mid-output and unusual wording. "
                "[Code and evaluation report](https://github.com/rachelcooray/receiptcheck).")

if __name__ == "__main__":
    demo.launch()
