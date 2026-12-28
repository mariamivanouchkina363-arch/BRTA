# Beyond Round-Trip Accuracy (BRTA)

Official standalone code repository for **Beyond Round-Trip Accuracy: Auditing and Calibrating Inference-Time Scaling for Retrosynthesis**.

This repository provides a self-contained implementation of the graph discrete flow matching and Markov bridge backbones (`brta_flow/`), self-trained Molecular Transformer forward verifiers (`mt_forward/`), inference-time FK-SMC steering, **KBT-global** budget-conditioned KL calibration with **Identity-Guard**, statistical audit suite, and training/evaluation scripts across all five USPTO-50k settings (`RPF-512` 3-seed, `RetroBridge-512`, `RPF-OOD666`, `RT5v2-512`, and `GT4SD-512`).

---

## Key Components

- **Self-Contained Graph Flow & Steering Toolkit (`brta_flow/`)**: Graph discrete flow matching (`GraphDiscreteFM`), cosine Markov bridge (`GraphMarkovBridge`), `GraphTransformer`, USPTO-50k graph dataset utilities (with native PyTorch `scatter_reduce` requiring no `torch_scatter` build), PyTorch Molecular Transformer forward shim, and inference-time steering (`brta_flow/steering/`: systematic ESS-gated FK-SMC and smooth ensemble rewards).
- **Verifier & Goodhart Audit (`audit/`, `scripts/round12..round16`, `round22..round28`)**: Quantifies same-split verifier agreement across seeds and architectures (`seed4` 4L vs. `het6L` 6L Pre-LN), cross-corpus divergence against external patent verifiers (`IBM GT4SD`, `ReactionT5v2-ORD`, `USPTO-MIT`), unsupervised atom mapping (`RXNMapper`), and RDKit chemical validity (`SV`, `SAscore`, spectator-salt `IdHack%`).
- **Mid-Trajectory FK-SMC vs. Equal-NFE Terminal Tilting (`brta_flow/steering/`, `scripts/round11..round14`)**: KV-cached Molecular Transformer scoring, systematic ESS-gated Feynman–Kac SMC (`clean_mrr_diff`, `clean_ut_smooth_diff`, `clean_smooth_fixed`), and equal-NFE terminal `BoN-IS` / greedy baselines.
- **Dual-Proxy `KBT-global` + `Identity-Guard` (`scripts/round19_kbt_adaptive_tilting.py`)**: Deterministic spectator-salt copy filtering (`Identity-Guard`), untuned dual-source smooth-rank ensembling ($\tilde{r}_{\mathrm{ens}} = \frac{1}{2}(\tilde{r}_{\mathrm{ORD}} + \tilde{r}_{\mathrm{W50k}})$), and label-free average-KL temperature calibration via 50-step bisection solving $\bar{D}(\bar{\lambda}) = \delta$ on unlabeled calibration batches.
- **Cross-Backbone & OOD Reproduction (`scripts/round17..round21`)**: Full 666-target unseen-center Choe OOD split (`RPF-OOD666`), 3-seed discrete flow matching (`RPF-512`), cosine Markov bridge training & evaluation (`RetroBridge-512`), and Seq2Seq backbones (`ReactionT5v2-512`, `GT4SD-512`).

---

## Repository Layout

```text
BRTA/
├── brta_flow/                   # Self-contained graph flow matching, Markov bridge & steering toolkit
│   ├── config/                  # Workspace, device, and logging configuration
│   ├── configs/                 # Baseline graph discrete flow matching experiment config
│   ├── datasets/                # USPTO-50k graph dataset, atom/bond encoders, reaction info
│   ├── models/                  # GraphTransformer architecture
│   ├── methods/                 # GraphDiscreteFM, GraphMarkovBridge, FK-SMC, rewards, schedulers
│   ├── steering/                # CorrectedSMCSteering, EnsembleSoftReward, MTForwardBinaryReward
│   ├── optimizers/              # AdamW & learning-rate schedulers
│   ├── problems/                # Retrosynthesis training and sampling problem definition
│   ├── utils/                   # Graph/SMILES conversion, native scatter_max, MT forward shim
│   ├── logger/                  # Structured metric and trajectory logging
│   ├── runner/                  # Local and distributed CLI experiment runner
│   ├── experiment.py            # Training loop and checkpoint manager
│   └── experiment_eval.py       # Checkpoint evaluator
├── mt_forward/                  # Self-trained PyTorch Molecular Transformer forward verifiers (4L / 6L Pre-LN, KV-cache)
│   ├── configs.py               # Model & training configuration
│   ├── data_prep.py             # Tokenization & vocabulary builder
│   ├── model.py                 # TransformerSeq2Seq with KV-cached beam search
│   ├── smi_utils.py             # RDKit canonicalization, Schwaller tokenizer, vocabulary
│   ├── train.py                 # Forward oracle trainer (4L and heterogeneous 6L Pre-LN)
│   └── translate.py             # Batched beam decoding & multi-seed ensemble wrapper
├── audit/                       # Forward verifier & seesaw diagnostics
│   ├── audit_oracle.py
│   └── seesaw.py
├── evalx/                       # OOD split generator & round-trip evaluation
│   ├── make_ood_split.py        # Choe unseen-center OOD split extractor (666 / 5,007)
│   └── round_trip.py
├── scripts/                     # Data prep, steering, KBT-global calibration, audits, and plotting
│   ├── run_preprocess.py        # USPTO-50k graph preprocessing
│   ├── prepare_rsf_aligned_*.py # Graph-cache-aligned forward MT dataset builders
│   ├── verify_*.py              # Graph-path alignment & representation-gap diagnostics
│   ├── round11..round14_*.py    # FK-SMC variants, held-out oracles, N=200 scaling
│   ├── round15..round16_*.py    # External multi-verifier audit & Strong-ORD / IG calibration
│   ├── round17..round18_*.py    # RPF-OOD666 & Seq2Seq backbones (RT5v2-512, GT4SD-512)
│   ├── round19_kbt_adaptive_tilting.py   # KBT-global, KBT-local, ESS-local, Theorem 1 audit
│   ├── round20_exp15_rpf_3seed.py        # 3-seed RPF-512 (seeds 42, 1024, 2025)
│   ├── round21_exp16_retrobridge.py      # RetroBridge cosine Markov bridge training & eval
│   ├── round22..round28_*.py    # Statistical audits (paired CIs, NI tests, 2x2 tables, transfer)
│   ├── generate_figures.py      # Vector PDF figure generator (Figures 1–4)
│   └── queues/                  # Standalone shell scripts for training & evaluation stages
├── tests/smoke_test.py          # Minimal graph-flow sampling smoke test
├── requirements.txt             # Verified Python dependencies
└── LICENSE                      # MIT License
```

---

## Environment Setup

Tested on Python 3.10, PyTorch 2.4.0 (CUDA 12.1), RDKit 2023.9.5, PyTorch Geometric 2.5.3, Transformers 4.46.3, and `rxnmapper 0.4.3` on a single NVIDIA A40 (46 GB VRAM). No external repository clone or custom C++ `torch-scatter` build is required.

### 1. Install Dependencies and Preprocess USPTO-50k

```bash
bash scripts/queues/setup_env.sh
```

This creates `.venv/`, installs `requirements.txt`, downloads USPTO-50k (`Zenodo 8114657`), and runs graph preprocessing into `workspace/datasets/USPTO/`.

### 2. Configure Directory Environment Variables (Optional)

All scripts default to subdirectories under the repository root and support overrides:

```bash
export BRTA_ROOT="$(pwd)"
export RETRO_WORKSPACE="$BRTA_ROOT/workspace"
export BRTA_OUTPUT_DIR="$BRTA_ROOT/outputs"
export BRTA_MT_MODELS_DIR="$BRTA_ROOT/mt_forward/models"
export BRTA_EXTERNAL_ORACLES_DIR="$BRTA_ROOT/external_oracles"
export BRTA_OOD_CSV="$BRTA_ROOT/data/ood_rsf_aligned/ood_test_indices.csv"
```

### 3. Download External Pretrained Verifiers & Seq2Seq Backbones

Place the HuggingFace checkpoints under `$BRTA_EXTERNAL_ORACLES_DIR/` using the directory names expected by the evaluation scripts:

| Local Subdirectory | HuggingFace Repository | Role |
| :--- | :--- | :--- |
| `ReactionT5v2-forward` | `sagawa/ReactionT5v2-forward` | `Strong-ORD` forward proxy & evaluator |
| `ReactionT5v2-forward-USPTO_MIT` | `sagawa/ReactionT5v2-forward-USPTO_MIT` | `MIT1` forward evaluator |
| `GT4SD-text-chem-t5-base-augm` | `GT4SD/multitask-text-and-chemistry-t5-base-augm` | `GT1` forward evaluator & `GT4SD-512` backbone |
| `ReactionT5v2-retrosynthesis-USPTO_50k` | `sagawa/ReactionT5v2-retrosynthesis-USPTO_50k` | `RT5v2-512` Seq2Seq backbone |

```bash
mkdir -p "$BRTA_EXTERNAL_ORACLES_DIR"
huggingface-cli download sagawa/ReactionT5v2-forward --local-dir "$BRTA_EXTERNAL_ORACLES_DIR/ReactionT5v2-forward"
huggingface-cli download sagawa/ReactionT5v2-forward-USPTO_MIT --local-dir "$BRTA_EXTERNAL_ORACLES_DIR/ReactionT5v2-forward-USPTO_MIT"
huggingface-cli download GT4SD/multitask-text-and-chemistry-t5-base-augm --local-dir "$BRTA_EXTERNAL_ORACLES_DIR/GT4SD-text-chem-t5-base-augm"
huggingface-cli download sagawa/ReactionT5v2-retrosynthesis-USPTO_50k --local-dir "$BRTA_EXTERNAL_ORACLES_DIR/ReactionT5v2-retrosynthesis-USPTO_50k"
```

---

## Reproducing the Experiments

### Stage 1: Graph-Path Aligned Data, OOD Split & Forward Oracles

1. **Train the `RPF` discrete flow matching generator** (300 epochs, saves `model_epoch_300.pt` under `$RETRO_WORKSPACE/experiments/discrete_fm_product/baseline/`):
   ```bash
   python -m brta_flow.configs.product_baseline --local
   ```
2. **Build graph-cache-aligned & graph-path forward datasets and Choe OOD split**:
   ```bash
   python scripts/prepare_rsf_aligned_mt.py
   python scripts/verify_cpu4_graphpath_data.py
   python evalx/make_ood_split.py \
       --train_csv mt_forward/data_rsf_aligned/uspto50k_train.csv \
       --test_csv mt_forward/data_rsf_aligned/uspto50k_test.csv \
       --out_dir data/ood_rsf_aligned
   ```
3. **Train `Weak-50k` 3-seed forward ensemble (`s1/s2/s3`) and held-out same-split oracles (`seed4`, `het6L`)**:
   ```bash
   bash scripts/queues/run_mt_queue.sh
   bash scripts/queues/run_heldout_oracles_queue.sh
   ```

### Stage 2: FK-SMC Steering & Equal-NFE Terminal Scaling (Table 1)

```bash
python scripts/round11_unguided512_and_bon.py
bash scripts/queues/run_round11_queue.sh         # hard_baseline, smc_only, soft_only, ours_full
bash scripts/queues/run_round13_clean_queue.sh   # KV-cached clean_mrr_diff
bash scripts/queues/run_phase_a1_queue.sh        # clean_ut_smooth_diff, clean_smooth_fixed, N=200 scaling
```

### Stage 3: Multi-Verifier External Evaluation & Strong-Proxy Audit

```bash
python scripts/round15_phase_a2_external_eval.py
bash scripts/queues/run_phase_b0_queue.sh
```

### Stage 4: Five-Setting `KBT-global` + `Identity-Guard` Calibration (Table 2 & Figs. 1–4)

```bash
bash scripts/queues/run_phase_b1_ood666_queue.sh          # RPF-OOD666 (n=666, N=200)
bash scripts/queues/run_phase_b1_cross_backbone_queue.sh  # GT4SD-512 & RT5v2-512 (n=512, N=50)
python scripts/round19_kbt_adaptive_tilting.py            # KBT-global / KBT-local / ESS-local & Thm. 1 audit
bash scripts/queues/run_exp15_exp16_queue.sh              # 3-seed RPF-512 & RetroBridge training/eval
```

### Stage 5: Statistical Audits & Paper Figures (CPU-only)

Once the Stage 2–4 summary JSONs and frozen caches reside in `$BRTA_OUTPUT_DIR/`:

```bash
python scripts/round22_exp17a_local_audit.py
python scripts/round22_exp17b_remote_audit.py
python scripts/round23_exp18_review_audit.py
python scripts/round24_exp19_round2_audit.py
python scripts/round25_exp20_round3_audit.py
python scripts/round26_exp21_round4_audit.py
python scripts/round27_exp22_server_closure.py
python scripts/round28_exp23_round5_audit.py
python scripts/generate_figures.py
```

---

## Summary of Main Five-Setting Results (`Ens + Identity-Guard`, $\delta=0.15$)

| Setting | Backbone ($N$) | Unguided Exact-1 | Greedy+IG Exact-1 | `KBT-global` Exact-1 | Unguided `GT1` | `KBT-global` `GT1` | Realized Mean KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RPF-512` (3 seeds) | DFM ($200$) | $49.87 \pm 0.30$ | $32.03 \pm 0.39$ | $48.37 \pm 0.30$ | $51.04 \pm 0.30$ | **$54.36 \pm 0.69$** | `0.150` |
| `RetroBridge-512` | Markov Bridge ($200$) | $45.70$ | $28.91$ | $45.90$ | $52.54$ | **$56.25$** | `0.150` |
| `RPF-OOD666` | DFM OOD ($200$) | $24.77$ | $13.21$ | $24.47$ | $45.95$ | **$50.45$** | `0.150` |
| `RT5v2-512` | Seq2Seq ($50$) | $71.09$ | $64.06$ | $70.31$ | $49.22$ | $51.17$ | `0.152` |
| `GT4SD-512` | Weak Seq2Seq ($50$) | $6.45$ | --- | **$12.50$** | $32.42$ | **$69.73$** | `0.151` |

---

## License

This project is released under the [MIT License](LICENSE).
