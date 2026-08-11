# Models

This directory contains short public samples, not the full model implementation.

The evaluated model family includes:

- Static temporal aggregation baseline
- No-routing cross-attention/context model
- QGSTR with question-guided sparse temporal routing

The architecture is summarized in `docs/architecture.pdf` and `docs/figures/qgstr_architecture.png`.

Sample files:

- `cross_attention_sample.py`: compact cross-attention block interface
- `router_sample.py`: compact question-guided sparse router
- `qgstr_sample.py`: compact QGSTR classifier skeleton
