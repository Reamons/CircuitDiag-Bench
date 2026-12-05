# CircuitDiag-Bench — Hardware & Embedded Systems Fault-Diagnosis LLM Benchmark

**Author:** Egemen Köksal (126815010)  
**Course:** EEEN566  
**Public Repository:** https://github.com/Reamons/CircuitDiag-Bench

---

## Overview

**CircuitDiag-Bench** is an original, 100% objective, physics-verified benchmark of **60 zero-shot test cases** evaluating whether Large Language Models (LLMs) can perform inverse causal fault diagnosis on electrical and embedded hardware circuits from lab-bench measurements.

### Dataset Summary (`data/`)
* **60 original zero-shot test cases** (`0% train / 100% test`) in both JSON (`data/circuitdiag_dataset.json`) and CSV (`data/circuitdiag_dataset.csv`).
* **5 domains × 12 cases each:** DC & Resistor Networks, Semiconductors & Power, Op-Amps & Filters, Digital Logic & Timing, and Embedded Systems & Buses.
* **Balanced difficulty:** 20 Easy, 20 Medium, 20 Hard.
* **Balanced answer key:** 15 A, 15 B, 15 C, 15 D overall (and 3/3/3/3 within each domain), giving an exact 25.0% uniform random baseline.
* **Physics verification:** All quantitative calculations are programmatically checked via assertions in `scripts/generate_dataset.py`.

---

## Evaluation Results (NVIDIA RTX 5070 Laptop GPU, `bfloat16`, Greedy Decoding)

| Rank | Model | Lab | Params | Overall Accuracy | Easy | Medium | Hard |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Qwen3-0.6B** | Alibaba | 0.6B | **68.33% (41/60)** | 60.0% | 70.0% | 75.0% |
| 2 | **Qwen2.5-1.5B-Instruct** | Alibaba | 1.5B | **66.67% (40/60)** | 55.0% | 60.0% | 85.0% |
| 3 | **Qwen2.5-0.5B-Instruct** | Alibaba | 0.5B | **53.33% (32/60)** | 30.0% | 60.0% | 70.0% |
| 4 | **Granite-4.0-350M** | IBM | 350M | **43.33% (26/60)** | 15.0% | 65.0% | 50.0% |
| 5 | **SmolLM2-360M-Instruct** | Hugging Face | 360M | **30.00% (18/60)** | 5.0% | 40.0% | 45.0% |
| — | *Random Chance Baseline* | *Uniform* | — | *25.00% (15/60)* | *25.0%* | *25.0%* | *25.0%* |

All five models achieved **100.0% format compliance** across all 60 items.

---

## Repository Structure

```text
├── EEEN566_CircuitDiag_Bench_Report_Egemen_Koksal_126815010.pdf   # Project report
├── README.md                                                      # Project overview & instructions
├── requirements.txt                                               # Python dependencies
├── data/
│   ├── circuitdiag_dataset.json                                   # 60 benchmark test cases (JSON)
│   └── circuitdiag_dataset.csv                                    # 60 benchmark test cases (CSV)
├── scripts/
│   └── generate_dataset.py                                        # Dataset generator & physics verifier
├── eval/
│   ├── evaluator.py                                               # Deterministic answer parser & metrics
│   ├── run_real_models.py                                         # Local GPU evaluation runner (5 LLMs)
│   ├── generate_charts.py                                         # Generates the 4 evaluation figures
│   └── results/                                                   # Raw model outputs & summary JSON
└── report/
    └── charts/                                                    # High-resolution evaluation plots (PNG)
```

---

## Reproducing the Results

```bash
pip install -r requirements.txt

# 1. Verify circuit physics assertions and regenerate dataset files
python scripts/generate_dataset.py

# 2. Run deterministic GPU evaluation across all 5 LLMs
python eval/run_real_models.py --force

# 3. Regenerate the 4 evaluation charts
python eval/generate_charts.py
```
