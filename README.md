# DynMemSoftmax reproducibility package

This package accompanies the held-out evaluations in *DynMemSoftmax: A Differentiable Temporal Activation Layer for Noise-Robust Sequence Classification*. It includes the experimental drivers, input checksums, 1,040 per-seed result files (including the simplex weight-tuning study in `tune_weights.py`) and the analysis for manuscript Tables 3–6 and Supplementary Tables S1–S10, S15–S30, and S31–S33.

## Recalculate the tables from archived results

From the repository root, with Python 3.9 and NumPy:

    python3.9 -m venv .venv
    source .venv/bin/activate
    python -m pip install numpy==1.26.4
    python reproduce.py tables --out tables

The command verifies all archived JSON checksums and recomputes the LaTeX table rows. In the output, files beginning with 03-04, 07-08 and 09-10 contain two sets of rows each. The all-methods file gives secondary metrics for all eleven original comparators. For this file F1, sensitivity and precision are fractions; the corresponding headline tables use percent. All differences use unrounded seed-level values.

## Train from source

The original jobs used Linux x86-64, Python 3.9, single-thread CPU PyTorch 2.5.1 and deterministic algorithms. From the same activated environment:

    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python reproduce.py train --work ../dynmem-rerun

Choose a new work directory. The command downloads the measured inputs from the two custodians, checks all 34 SHA-256 digests, runs the six experiment stages and regenerates the tables. The command runs serially. Individual drivers can also be run by dataset/backbone cell on independent CPU workers from a work directory containing the verified data. Models are evaluated after the final epoch. Cross-platform floating-point differences can affect training.

| Paper / Supplement tables | Driver | Result directory |
|---|---|---|
| Table S1 and Tables S15–S30 (all-method metrics) | experiment.py | results |
| Table S2 | memory_ablation.py | memory-results |
| Tables S3–S4 | synthetic_factorial.py | factorial-results |
| Manuscript Tables 3–6 (Supplementary Tables S5–S6) | matched_softmax.py | matched-results |
| Tables S7–S8 | matched_softmax.py with --detection | detection-results |
| Tables S9–S10 | validation_threshold.py | threshold-results |
| Manuscript Tables 3 & 5 (val-tuned) and Tables S31–S33 | tune_weights.py (`summarize_tune.py`) | tune-results |

The design module lists seeds 40–49 and the dataset/backbone order. The experiment module defines the splits and preprocessing. Both synthetic tasks use 60/20/20 separate windows. CWRU records 105/106 train, 107 validates and 108 tests (80/40/40 windows). The positive class is a standardized amplitude excursion. MIT-BIH records 100, 101, 103, 105, 106 and 115 train; 119 and 200 validate; 203 and 215 test (60/20/20 windows). Labels mark intervals around the selected beats. Each window contains 150 samples.

FDpS counts contiguous false-positive runs within each window. Sensitivity is calculated over samples. Thresholds for Tables S9–S10 match validation sensitivity at the lowest common attainable level of at least 90%, then remain fixed on test. Table captions specify the families of paired sign-flip tests and Holm corrections.

Measured input files remain with the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) and [PhysioNet MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/). Consult each distributor for data terms and attribution.
