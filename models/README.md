# Trained PEGASUS LoRA Adapters

This repository includes two validation-selected LoRA adapters:

| Model | Input | Selected checkpoint |
|---|---|---|
| PEGASUS v1 | Article abstract | Epoch 1 |
| PEGASUS v2 | Abstract, topic and keywords | Epoch 2 |

Both adapters use the pretrained google/pegasus-xsum base model.

The base model and tokenizer are downloaded from Hugging Face
automatically when not already cached.

## Usage

From the repository root:

    python -m pip install -r requirements-demo.txt
    python app.py

No retraining or original NYT dataset is required for inference.

The original dataset, full model checkpoints, optimizer states
and private evaluation records are not included.

GPU inference has been tested on an NVIDIA RTX 4060.
Independent installation and CPU inference remain to be verified.

Model artifacts are subject to their applicable licensing terms.
