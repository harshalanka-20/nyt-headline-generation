# Time-Aware News Headline Generation

Comparative NLP study of recurrent and transformer-based headline generation, editorial metadata conditioning, and temporal evaluation. Developed as a team project in the Natural Language Processing course at Worcester Polytechnic Institute (Fall 2026).

## Overview

The task is to generate a headline from an article abstract, optionally using existing editorial topic and keyword fields. The published title is the reference target, never a model input. The study compares six systems on chronologically separated news articles.

## Highlights

- Six-system benchmark on 19,280 chronologically held-out articles, with 17.36% relative ROUGE-L improvement for metadata-conditioned PEGASUS over the abstract-only version.
- Parameter-efficient fine-tuning, temporal and topic analysis, paired bootstrap intervals and blinded human evaluation.
- Local GPU-tested inference CLI and Gradio comparison application; requires the two matching trained adapters (see model instructions below).

## Workflow

```mermaid
flowchart LR
    A[Article abstract] --> B[Abstract-only prompt]
    A --> C[Metadata-conditioned prompt]
    M[Editorial topic and keywords] --> C
    B --> D[PEGASUS v1 + LoRA]
    C --> E[PEGASUS v2 + LoRA]
    D --> F[Generated headlines]
    E --> F
    F --> G[ROUGE / BERTScore / NLI / human evaluation]
    R[Reference headline: evaluation only] --> G
```

## Dataset and protocol

Source: [NYT News Dataset 2008–2021](https://www.kaggle.com/datasets/brendanmiles/nyt-news-dataset-20082021), Brendan Miles. Of 106,506 raw records, 103,818 were retained after cleaning and deduplication.

| Split | Years | Articles |
|---|---|---:|
| Train | 2008–2017 | 78,451 |
| Validation | 2018 | 6,087 |
| Test | 2019–2021 | 19,280 |

Raw data, full model checkpoints and private evaluation artifacts are not bundled. The demo requires the two small trained LoRA adapters; see the instructions below. See [data instructions](data/README.md) and [model instructions](models/README.md). Obtain data independently under applicable terms. Some development decisions followed exploratory test-period analysis; the test should not be described as entirely untouched.

## Reported experimental results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|
| Lead-12 | 0.151198 | 0.022673 | 0.131126 | 0.855540 |
| Attention LSTM | 0.105610 | 0.013987 | 0.098388 | 0.802846 |
| Standard T5-small | 0.189744 | 0.034810 | 0.167455 | 0.869222 |
| Metadata T5-small | 0.224548 | 0.051719 | 0.197704 | 0.873578 |
| PEGASUS-XSum LoRA v1 | 0.233680 | 0.066702 | 0.200955 | 0.883398 |
| **PEGASUS-XSum LoRA v2** | **0.280331** | **0.084980** | **0.235831** | **0.887568** |

![Reported ROUGE-L comparison](figures/rouge_l_comparison.png)

ROUGE is mean article-level F1 with stemming over 19,280 articles. BERTScore uses `roberta-large` over 19,279 matched articles after one common exclusion. Values are reported from the original team report and saved notebook outputs, not newly recomputed by this repository.

- PEGASUS v2 improved ROUGE-L by 17.36% relative to v1 (absolute difference 0.034876; paired 95% bootstrap interval [0.033062, 0.036681]).
- Both PEGASUS variants used 1,572,864 trainable parameters out of 571,321,344 (about 0.275%), with LoRA rank 8, alpha 16, dropout 0.05 and q/v projections.
- The blinded human study covered 90 articles, 270 unique generated headlines and 540 individual ratings. Relative to v1, v2's factual-support and event-coverage ratings improved, with Holm-adjusted permutation-test support. The observed difference in NLI contradiction probability was not statistically established.
- Metadata T5 led observed ROUGE-L in 2021; PEGASUS v1 led v2 on 2021 BERTScore F1. Aggregate results do not imply uniform superiority.

Five supplementary validation pilots examined copying, isolated metadata fields, retrieval context and frozen reranking. These are separate from full-test findings. See [results provenance](results/README.md).

## Run the lightweight tools

Python 3 is required. The prompt and summary tools and nine core tests use only the standard library. The optional preprocessing test requires pandas:

```bash
python -m unittest discover -s tests -v
python -m src.summary
python -m src.inference --mode metadata --abstract "A research team tested a new battery design in a laboratory." --topic U.S. --keywords "battery research" --prompt-only
```

The example is synthetic. For model inference, first install the dependencies and provide your own matching, locally available LoRA adapter:

```bash
python -m pip install -r requirements.txt
python -m src.inference --mode metadata --adapter "path/to/v2/best_adapter" --abstract "A research team tested a new battery design in a laboratory." --topic U.S. --keywords "battery research"
```

The adapter must match the selected input mode. The original PEGASUS base model may be downloaded from Hugging Face. A GPU is recommended. Both original best adapters were successfully loaded and used for a synthetic-input CUDA smoke test on Windows (Python 3.11.0, PyTorch 2.13.0+cu130, Transformers 5.22.2, PEFT 0.21.3). The positional-embedding load notices also appeared during the original experiments; the smoke test does not establish numerical equivalence to cached predictions. No model training is triggered by the CLI.

## Local comparison demo

With Python 3.11 recommended, install the inference and demo dependencies and launch:

```bash
python -m pip install -r requirements-demo.txt
python app.py
```

The application looks for the two matching trained adapters in `models/pegasus-v1/` and `models/pegasus-v2/`. If the files are not distributed with your copy, obtain authorized copies as described in [model instructions](models/README.md). You can also override their locations with `python app.py --v1 "path/to/v1/best_adapter" --v2 "path/to/v2/best_adapter" --device auto`. CPU mode is supported by the implementation but has not been tested end to end; a compatible GPU is recommended. First launch may require a substantial base-model download.

The application opens a local browser interface. It compares both original trained variants sequentially to limit simultaneous GPU memory use. Reported elapsed time includes model loading; it is not a pure generation-latency benchmark. No public sharing link is created. The application requires locally available adapters and may download the pretrained base model on first use. The comparison interface was successfully exercised with both trained adapters on a Windows RTX 4060 laptop using synthetic input. The comparison interface is an inference-only extension; the original evaluation is not recomputed by the demo.

![Local Gradio comparison with synthetic input](figures/local_demo.png)

Screenshot from the successful local Windows demo. The displayed times include model loading and are not comparable inference-speed measurements.

## Reproducibility checks

The previously saved checkpoint audit found 48/48 exact matches for each of Standard T5 and Metadata T5, including 16 examples per test year. Both PEGASUS adapters passed functional CUDA inference tests, but exact replay of their cached test predictions has not been verified. See [reproducibility](docs/reproducibility.md) and [observed environment](docs/environment.md).

For an optional read-only raw-data preprocessing check, install pandas and run `python -m src.preprocessing --csv "path/to/NYT_Dataset.csv"`. The original dataset is not bundled.

## Limitations

Editorial metadata may not be available before publication. The two PEGASUS systems use different selected epochs and prompt lengths; their comparison is not a single-variable causal intervention. The corpus has one publisher and three topics. Reference similarity does not establish factual correctness; NLI is a proxy and the balanced human sample is not representative of the full test distribution. Temporal variation alone does not prove concept drift.

## Contributors

Original WPI Team 7: Venkata Sai Harsha Lanka, Prem Sai Shankar Nama, Musaib Rahil Ali Mohammed, Vishnu Priyanka Cherukupalli, and Raghavandhara Reddy Janammagari. Instructor: Prof. Xiaozhong Liu.

Team-project publication permission is confirmed by the repository owner; third-party data and model redistribution remain subject to their applicable terms. No license is asserted over shared coursework, third-party data, or model artifacts.

## Repository status

The [research notebook archive](notebooks/) and [training implementations](training_code/) preserve the original source with cleared outputs and execution safeguards. See [reproducibility guide](docs/reproducibility.md) for full-analysis requirements. Aggregate result inspection and prompt tests do not constitute reproduction of the original benchmark. The archived notebooks have not been rerun after cleanup.
