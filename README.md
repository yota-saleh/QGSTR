# Question-Guided Sparse Temporal Routing (QGSTR)

Public research summary for QGSTR video question answering experiments on MSVD-QA and MSRVTT-QA.

This repository contains the architecture overview, public dataset links, sanitized experiment configuration examples, short illustrative code samples, final evaluation metrics, and result figures for three evaluated models:

- **M1 Static Baseline**: uniform temporal aggregation without cross-attention or context.
- **M2 No Routing**: cross-attention and context with mean temporal aggregation.
- **M3 QGSTR**: cross-attention, context, and question-guided sparse temporal routing.

The public version intentionally does **not** include the full training implementation, raw datasets, answer vocabularies, preprocessing outputs, checkpoints, model weights, or private machine/HPC paths.

## Architecture

![QGSTR architecture](docs/figures/qgstr_architecture.png)

The PDF version is available at [docs/architecture.pdf](docs/architecture.pdf).

## Final Test Results

| Dataset | Model | Loss | Top-1 All | Top-3 All | Top-1 Known/In-Vocab | Top-3 Known/In-Vocab |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSVD | M1 Static Baseline | 3.9093 | 29.14% | 46.43% | 31.06% | 49.49% |
| MSRVTT | M1 Static Baseline | 3.8320 | 34.81% | 51.67% | 35.67% | 52.95% |
| MSVD | M2 No Routing | 3.0964 | 48.32% | 64.47% | 51.50% | 68.72% |
| MSRVTT | M2 No Routing | 3.0513 | 46.04% | 63.84% | 47.18% | 65.43% |
| MSVD | M3 QGSTR | 2.7692 | 53.94% | 69.72% | 57.50% | 74.31% |
| MSRVTT | M3 QGSTR | 3.1480 | 45.78% | 63.48% | 46.92% | 65.05% |

## Result Figures

![Final model comparison](results/figures/final_model_comparison.png)

![Validation curves](results/figures/validation_top1_curves.png)

## Repository Layout

```text
QGSTR/
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- configs/
|   |-- msvd.yaml
|   `-- msrvtt.yaml
|-- preprocessing/
|   |-- README.md
|   |-- build_context_sample.py
|   |-- build_vocab_sample.py
|   `-- split_dataset_sample.py
|-- datasets/
|   `-- README.md
|-- models/
|   |-- README.md
|   |-- cross_attention_sample.py
|   |-- qgstr_sample.py
|   `-- router_sample.py
|-- training/
|   |-- README.md
|   |-- evaluate_sample.py
|   |-- inference_sample.py
|   `-- train_sample.py
|-- utils/
|   `-- README.md
|-- checkpoints/
|   `-- README.md
|-- docs/
|   |-- architecture.pdf
|   `-- figures/
`-- results/
    |-- figures/
    |-- histories/
    `-- metrics/
```

## Data Availability

The datasets analysed during this study are publicly available from the following sources:

- MSVD-QA: https://github.com/xudejing/video-question-answering
- MSRVTT-QA: https://huggingface.co/datasets/shiyili1111/MSR-VTT

The data preprocessing procedures, dataset preparation pipeline, train/validation/test splits, and additional resources required to reproduce the experiments are documented in the accompanying project materials.

## What Is Not Public

For research-control and storage reasons, this public repository does not contain:

- Full source code for the training and preprocessing pipeline
- Raw videos, raw annotations, extracted features, or generated dataset files
- Answer vocabulary files
- Checkpoints, model weights, or optimizer states
- Full notebooks or private experiment logs

The Python files in `models/`, `training/`, and `preprocessing/` are short public samples that document the main tensor flow and project design. They are not drop-in replacements for the full experimental code.

## Requirements

The listed requirements follow the lightweight HPC environment used for the experiments. PyTorch is not pinned in `requirements.txt` because the HPC server provides its own CUDA/PyTorch build.

```bash
pip install -r requirements.txt
```

## Citation

If you use this repository as a reference, please cite the accompanying QGSTR paper/project.
