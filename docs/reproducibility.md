# Reproducibility guide

## Public quick start

Run `python -m src.summary` and `python -m unittest discover -s tests -v` from the repository root. These use reported aggregate data, not a new benchmark. The Gradio demo requires the original matching LoRA adapters and pretrained base model.

## Original research notebooks

The consolidated analysis and three supporting training notebooks retain the original research code. Outputs and execution counts have been cleared. The public copy excludes raw and processed article data, per-article predictions, reviewer records, private label keys, and full model weights. The two small demo adapters are separate from the research archive and may be supplied only where redistribution is permitted. Training and final-test flags that were enabled have been reset; inline package installation commands have been disabled. Notebook execution is not required for the demo.

To reproduce the full research locally, obtain authorized copies of the required original artifacts and make a **separate disposable working copy** of the original project with its `data/`, `models/`, and `results/` layout. Launch the Jupyter kernel with that working directory; use the notebook copies in that workspace. Install research dependencies in an isolated environment if needed. Do not run training notebooks against the only copy of your saved checkpoints.

For training notebooks, explicitly create a `.research_workspace` marker in the scratch root and set `NYT_ALLOW_RESEARCH_EXECUTION=1` in the shell before starting Jupyter. Review cells and flags individually. The initial guard is a workflow safeguard, not a security boundary: later cells may write files or run expensive evaluation if executed independently. The full notebook pipeline has not been rerun after cleanup.

## Verified local inference environment

Windows, Python 3.11.0, RTX 4060 Laptop GPU, CUDA available. User-reported installed versions: PyTorch 2.13.0+cu130, Transformers 5.22.2, PEFT 0.21.3, Accelerate 1.15.0, SentencePiece 0.2.3, Safetensors 0.8.0. These are observations, not a portable lock file. Both original adapters loaded and produced text via CLI and local Gradio. Positional-embedding notices and generation configuration warnings occurred. Exact cached-prediction parity has not been established by this smoke test.

## Results

Published aggregate tables are reported results or original saved summaries; no new evaluation is implied. Refer to `results/README.md`.

## Saved checkpoint audit

The original Standard T5 and Metadata T5 checkpoint audit reported 48/48 exact matches for each model (16/16 in each of 2019, 2020 and 2021). See the two checkpoint-audit CSVs in `results/`. These were previously saved results, not a fresh replay. The PEGASUS adapters have different SHA-256 digests and both passed a synthetic-input GPU smoke test; exact cached prediction parity for PEGASUS remains unverified. See [observed environment](environment.md).
