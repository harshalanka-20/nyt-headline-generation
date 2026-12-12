"""Local-only interactive comparison of the two trained PEGASUS LoRA adapters."""
import argparse
from pathlib import Path
from threading import Lock
from time import perf_counter

from src.inference import build_prompt, default_adapter, generate

SYNTHETIC_ABSTRACT = (
    "Researchers at a university have developed a new battery technology that "
    "reduces charging time while improving energy efficiency. Initial laboratory "
    "experiments showed promising results, and the team plans to conduct larger "
    "trials next year."
)


def compare(abstract, topic, keywords, v1, v2, device="auto", generator=generate):
    """Return both predictions and elapsed times, including checkpoint loading."""
    p1 = build_prompt(abstract, "abstract")
    p2 = build_prompt(abstract, "metadata", topic, keywords)
    start = perf_counter()
    h1 = generator(p1, v1, device)
    t1 = perf_counter() - start
    start = perf_counter()
    h2 = generator(p2, v2, device)
    t2 = perf_counter() - start
    return h1, h2, f"v1: {t1:.2f} s | v2: {t2:.2f} s (includes model loading)"


def build_app(v1, v2, device="auto"):
    import gradio as gr
    lock = Lock()

    def run(abstract, topic, keywords):
        try:
            with lock:
                return compare(abstract, topic, keywords, v1, v2, device)
        except Exception as exc:
            # Local console retains the technical error; UI gives a brief explanation.
            print(f"Inference failed: {type(exc).__name__}: {exc}", flush=True)
            raise gr.Error("Inference failed. Check the terminal for details.") from exc

    with gr.Blocks(title="Time-Aware Headline Generation") as demo:
        gr.Markdown("# Metadata-Aware Headline Generation\nCompare the abstract-only and metadata-conditioned PEGASUS-XSum LoRA systems using your own or synthetic text.")
        abstract = gr.Textbox(label="Article abstract", lines=6, value=SYNTHETIC_ABSTRACT)
        with gr.Row():
            topic = gr.Textbox(label="Editorial topic (optional)", value="U.S.")
            keywords = gr.Textbox(label="Editorial keywords (optional)", value="battery technology, energy efficiency, university research")
        submit = gr.Button("Compare models", variant="primary")
        with gr.Row():
            h1 = gr.Textbox(label="PEGASUS v1 — abstract only", interactive=False)
            h2 = gr.Textbox(label="PEGASUS v2 — metadata aware", interactive=False)
        elapsed = gr.Textbox(label="End-to-end elapsed time", interactive=False)
        gr.Markdown("**Original reported benchmark (not live scores):** ROUGE-L 0.200955 (v1) vs 0.235831 (v2); BERTScore F1 0.883398 vs 0.887568. Generated text may omit or introduce details. Verify it against the source. A single example does not establish model superiority. Missing metadata is supported by the prompt formatter, but performance without metadata is not established here.")
        submit.click(run, inputs=[abstract, topic, keywords], outputs=[h1, h2, elapsed])
    return demo


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=default_adapter("abstract"))
    parser.add_argument("--v2", type=Path, default=default_adapter("metadata"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)
    for path in (args.v1, args.v2):
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (path / name).is_file():
                parser.error(f"Missing {name} in {path}. See models/README.md or specify --v1 and --v2.")
    return args


def main():
    args = parse_args()
    build_app(args.v1.resolve(), args.v2.resolve(), args.device).launch(
        server_name="127.0.0.1", share=False, inbrowser=True
    )


if __name__ == "__main__":
    main()
