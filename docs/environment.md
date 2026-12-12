# Observed local environment

Windows, Python 3.11.0, NVIDIA GeForce RTX 4060 Laptop GPU, CUDA available. Both original best PEGASUS adapters generated headlines through the CLI and local Gradio app. The following versions were reported by the local package inventory; this is **not** a portable lockfile or a verified fresh installation. Use the PyTorch distribution appropriate to your own hardware and OS.

```text
accelerate==1.15.0
bert-score==0.3.13
datasets==5.1.0
gradio==6.33.0
ipykernel==7.4.0
matplotlib==3.11.2
nbformat==5.11.1
numpy==1.26.4
pandas==3.0.3
peft==0.21.3
safetensors==0.8.0
scikit-learn==1.9.1
scipy==1.17.1
seaborn==0.13.2
sentence-transformers==6.2.0
sentencepiece==0.2.3
torch==2.13.0+cu130
transformers==5.22.2
```

`rouge-score`, `evaluate`, and `faiss-cpu` did not appear in the captured inventory. This is not proof they were absent from the original notebook kernel. Install the research requirements in an isolated environment if needed. Full notebook execution was not verified after cleanup.
