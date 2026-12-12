"""Inference-only CLI for the original PEGASUS-XSum LoRA prompt formats."""
import argparse
from pathlib import Path

BASE_MODEL = "google/pegasus-xsum"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_adapter(mode):
    names = {"abstract": "pegasus-v1", "metadata": "pegasus-v2"}
    if mode not in names:
        raise ValueError(f"Unknown mode: {mode}")
    return PROJECT_ROOT / "models" / names[mode]


def clean_field(value):
    text = str(value).strip()
    return "None" if text.lower() in {"", "nan", "none", "null"} else text


def build_prompt(abstract, mode, topic="", keywords=""):
    abstract = str(abstract).strip() if abstract is not None else ""
    if not abstract:
        raise ValueError("An abstract is required.")
    if mode == "abstract":
        return abstract
    if mode == "metadata":
        return (f"topic: {clean_field(topic)} keywords: {clean_field(keywords)} "
                f"abstract: {abstract}")
    raise ValueError(f"Unknown mode: {mode}")


def generate(prompt, adapter, device="auto"):
    adapter = Path(adapter).expanduser()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter}")
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from peft import PeftModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    dtype = (torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported()
             else torch.float16 if device == "cuda" else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).to(device).eval()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=192)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, num_beams=4, max_new_tokens=40,
                                early_stopping=True, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["abstract", "metadata"], required=True)
    parser.add_argument("--abstract", required=True)
    parser.add_argument("--topic", default="")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--adapter")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--prompt-only", action="store_true")
    args = parser.parse_args()
    prompt = build_prompt(args.abstract, args.mode, args.topic, args.keywords)
    if args.prompt_only:
        print(prompt)
        return
    print(generate(prompt, args.adapter or default_adapter(args.mode), args.device))


if __name__ == "__main__":
    main()
