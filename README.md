# ConsPWS

## Introduction

ConsPWS is a weakly supervised sequence label model for state recognition.
It combines observation rules (labeling functions) with a supplied transition
support graph, estimates rule reliabilities without target labels, and decodes
a state sequence.  Four transition variants are provided:

- `PWS`: independent aggregation, no transition information.
- `Diag`: persistence prior only.
- `Hard`: persistence plus hard support constraints.
- `Soft`: support constraints with a small leakage probability.

`ConsPWS+SC` selects among the four variants from unlabeled structural
evidence.  The repository also reproduces five weak-supervision baselines:
PWS, a learned-transition HMM, Linked HMM, Dawid-Skene, and FlyingSquid.

Code layout:

| Directory | Content |
|---|---|
| `dataset/` | dataset classes (`BaseDataset` + implementations) |
| `method/` | algorithm classes (`BaseMethod` + implementations) |
| `pipeline/` | experiment pipelines (`BasePipeline` + entry points) |
| `func/` | numerical utilities and model implementations |
| `data/` | datasets |
| `result/` | pipeline outputs |

## Getting Started

Requirements: Python 3.10+.

```bash
pip install -r requirements.txt
```

Data locations:

- `data/synthetic/`: six-state synthetic tiers, included in the repository.
- `data/pamap2/PAMAP2_Dataset/Protocol/`: PAMAP2 protocol files.
- `data/uci_har/UCI HAR Dataset/`: UCI HAR files.

## Experiment Entry Points

Every pipeline is a module with a small default case and writes JSON to
`result/`.  Command-line options allow larger runs.

```bash
# Synthetic clean / syn / heavy attribution
python -m pipeline.synthetic --tiers clean,syn,heavy --seeds 0 --iterations 10

# PAMAP2 and UCI HAR attribution
python -m pipeline.activity --datasets pamap2,uci --iterations 8

# Five-baseline SOTA comparison
python -m pipeline.sota --synthetic_seed 0 --pamap2_subject subject101 \
    --uci_subject 1 --iterations 10

# Structural-choice accuracy and regret
python -m pipeline.selection --datasets synthetic,pamap2,uci --iterations 10
```

Outputs:

- `result/synthetic.json`
- `result/activity.json`
- `result/sota.json`
- `result/selection.json`
