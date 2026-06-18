# Ensemble Privacy-Preserving Techniques in Machine Learning

A runnable research framework that trains an image classifier under **Federated Learning (FL)**
and layers on three complementary privacy technologies:

- **Differential Privacy (DP)** — per-sample gradient clipping + calibrated noise (Opacus DP-SGD),
  with a **measured** ε from an RDP accountant.
- **Homomorphic Encryption (HE)** — the server aggregates client updates entirely on CKKS
  ciphertext (TenSEAL); individual plaintext updates are never seen by the aggregator.
- **Multi-Party Computation (MPC)** — updates are additively secret-shared across parties so no
  single party observes an individual contribution.

The goal is to **compose all four techniques into one working pipeline** and **quantify the
privacy–utility trade-off** each layer introduces. The framework is dataset-agnostic; it ships
with CIFAR-10 as a reproducible proxy for the sensitive (e.g. healthcare) workloads that motivate
privacy-preserving ML.

---

## What this is (and isn't)

- **FL + DP are the real core.** Differential privacy uses Opacus DP-SGD and reports a **measured**
  ε from an RDP accountant — a genuine privacy guarantee, not a hand-set number.
- **HE and MPC are working *secure-aggregation* demonstrations.** They operate on the model
  updates at aggregation time (encrypt / secret-share + combine), not full encrypted training.
- **All numbers are measured.** Runs produce their own results; nothing is hard-coded.
- **Dataset: CIFAR-10.** It needs no credentials, partitions cleanly across federated clients, and
  gives stable, reproducible curves. The framework applies unchanged to tabular or clinical data.

---

## The five configurations

| Config           | FL | DP         | HE | MPC | Aggregation           |
|------------------|----|------------|----|-----|-----------------------|
| `basic_fl`       | ✓  | –          | –  | –   | plain FedAvg          |
| `fl_dp_low`      | ✓  | low noise  | –  | –   | plain FedAvg          |
| `fl_dp_high`     | ✓  | high noise | –  | –   | plain FedAvg          |
| `fl_dp_he`       | ✓  | low noise  | ✓  | –   | CKKS encrypted        |
| `full_ensemble`  | ✓  | low noise  | ✓  | ✓   | MPC secret-share → HE |

### Representative measured results (CIFAR-10, 30 rounds, 10 IID clients)

| Configuration   | Accuracy | Macro-F1 | Measured ε | Agg. overhead |
|-----------------|----------|----------|------------|---------------|
| `basic_fl`      | 67.1%    | 0.666    | n/a        | ~0.3 ms       |
| `fl_dp_low`     | 47.7%    | 0.466    | 15.25      | ~0.3 ms       |
| `fl_dp_high`    | 40.2%    | 0.373    | 2.06       | ~0.3 ms       |
| `fl_dp_he`      | 47.7%    | 0.466    | 15.25      | ~0.37 s       |
| `full_ensemble` | 47.7%    | 0.466    | 15.25      | ~0.13 s       |

Accuracy decreases monotonically as DP noise increases; HE and MPC preserve utility exactly (they
change only *how* the aggregate is computed, not the model that is learned) at a measurable
cryptographic cost. The absolute accuracies reflect a deliberately small, CKKS-friendly CNN trained
for only 30 rounds — the study targets the *relative* effect of each privacy layer, not
state-of-the-art CIFAR-10 accuracy. Your numbers will vary slightly with hardware and library
versions.

---

## How each technique maps to code

- **FL (FedAvg)** — [`ensemble_ppml/fl/{client,server}.py`](ensemble_ppml/fl/). Each round, sampled
  clients train locally on their CIFAR-10 shard and return parameter vectors; the server takes the
  sample-weighted average, `G_new = Σ wᵢ·Gᵢ`.
- **DP (Opacus)** — [`ensemble_ppml/privacy/dp.py`](ensemble_ppml/privacy/dp.py). Per-sample gradient
  clipping + Gaussian noise on each client; a persistent per-client `RDPAccountant` accumulates ε
  across rounds. A Laplace output-perturbation mechanism is also implemented.
- **HE (TenSEAL CKKS)** — [`ensemble_ppml/privacy/he.py`](ensemble_ppml/privacy/he.py). Client updates
  are encrypted, summed in ciphertext, and only the aggregate is decrypted.
- **MPC (secret sharing)** — [`ensemble_ppml/privacy/mpc.py`](ensemble_ppml/privacy/mpc.py). Updates
  split into additive shares across parties; party totals combine to the aggregate with no party
  seeing an individual update.
- **Full ensemble** — [`ensemble_ppml/fl/aggregation.py`](ensemble_ppml/fl/aggregation.py)
  (`he_mpc`): secret-share the updates, then HE-encrypt and homomorphically combine the per-party
  totals.

### Optimization techniques (config-gated, off by default)

Four additional configs demonstrate communication/privacy optimizations without changing the
canonical results:

| Config             | Technique |
|--------------------|-----------|
| `fl_compressed`    | Top-`k` update sparsification (communication efficiency, compression ratio ρ) |
| `fl_async`         | Asynchronous FedAsync staleness-weighted updates |
| `fl_adaptive_dp`   | Decaying-noise adaptive DP + enforced privacy budget (clients drop once ε ≥ ε_max) |
| `fl_dp_laplace`    | Laplace noise mechanism instead of Gaussian DP-SGD |

```bash
.venv/bin/python scripts/run_one.py config/fl_compressed.yaml   --set fl.rounds=8
.venv/bin/python scripts/run_one.py config/fl_async.yaml        --set fl.rounds=8
.venv/bin/python scripts/run_one.py config/fl_adaptive_dp.yaml  --set fl.rounds=8
.venv/bin/python scripts/run_one.py config/fl_dp_laplace.yaml   --set fl.rounds=8
```

---

## Repository layout

```
config/                 nine experiment YAMLs (5 canonical + 4 optimization demos)
ensemble_ppml/
  data/datasets.py      CIFAR-10 load + IID / Dirichlet client partition
  models/cnn.py         small GroupNorm CNN (~57k params, Opacus-compatible)
  fl/                   client, server, aggregation strategies, top-k compression
  privacy/              dp (Opacus), he (TenSEAL), mpc (secret sharing), budget
  eval/                 metrics, result tables, figures
  utils/                config, seeding, logging, device, param flatten/unflatten
  experiment.py         run one config end-to-end
scripts/
  run_all.py            run all 5 configs → tables + figures
  run_one.py            run a single config (debug one technique)
tests/                  pytest suite
requirements.txt
```

---

## Installation

Requires **Python 3.10–3.12** (3.13/3.14 may lack `opacus`/`tenseal` wheels). The heavy libraries
(torch, torchvision, numpy, pandas, matplotlib, seaborn, scikit-learn) usually already exist in an
Anaconda environment; only `opacus` and `tenseal` are extra.

```bash
# reuse an existing scientific-Python install and add the two missing libs
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install opacus tenseal

# or, from scratch:
.venv/bin/python -m pip install -r requirements.txt
```

---

## Getting CIFAR-10

CIFAR-10 needs **no credentials or login**. On first run, torchvision downloads it automatically to
`data/` (~170 MB). If that mirror is slow on your network, fetch the tarball once and drop it in:

```bash
mkdir -p data
curl -L -o data/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
# md5 must be c58f30108f718f92721af3b95e74349a
```

**Offline / no dataset yet?** Every command accepts `--set data.dataset=fake`, which uses a small
synthetic CIFAR-shaped dataset (no download) so you can exercise the full FL+DP+HE+MPC pipeline and
artifact generation immediately.

---

## Running experiments

```bash
# verify the whole pipeline with zero download (synthetic data)
.venv/bin/python scripts/run_all.py --quick --set data.dataset=fake

# fast smoke run of all 5 configs on real CIFAR-10 (few rounds/clients/samples)
.venv/bin/python scripts/run_all.py --quick

# full schedule, all 5 configs
.venv/bin/python scripts/run_all.py

# a subset, with overrides
.venv/bin/python scripts/run_all.py --configs basic_fl fl_dp_he --rounds 10

# one config, for debugging a single technique
.venv/bin/python scripts/run_one.py config/full_ensemble.yaml --set fl.rounds=5
```

Any config value can be overridden from the CLI with dotted `--set key.path=value` flags
(e.g. `--set dp.noise_multiplier=1.0 fl.lr=0.1`).

### Outputs (written to `results/`)

- `epsilon_table.csv` — measured ε + accuracy per config
- `metrics_table.csv` — precision / recall / F1 + aggregation overhead per config
- `fig1_accuracy.png` — accuracy bar chart
- `fig2_loss.png` — test loss over rounds
- `fig3_tradeoff.png` — privacy (ε) vs utility (F1)
- `results.json` — full per-round history

---

## Tests

```bash
.venv/bin/python -m pytest -q
```

Covers HE encrypt→sum→decrypt correctness, exact MPC reconstruction, equivalence of all four
aggregation methods, DP ε accounting (and that more noise ⇒ smaller ε), the Laplace mechanism, top-`k`
compression, privacy-budget enforcement, the optimization-technique server paths, and the parameter
flatten/unflatten roundtrip.

---

## Implementation notes

- **DP runs default to CPU**, where Opacus' per-sample-gradient hooks are most reliable (some ops
  are unsupported on Apple MPS); non-DP runs use MPS/CUDA when available. See
  [`ensemble_ppml/utils/device.py`](ensemble_ppml/utils/device.py).
- The CNN uses **GroupNorm** (not BatchNorm) and a global-average-pooling head (~57k params) to stay
  DP-compatible and keep CKKS aggregation tractable.
- **CKKS is approximate**: the decrypted aggregate matches the plaintext weighted mean to within
  ~10⁻³, which does not affect classification. HE/MPC configs therefore match plaintext aggregation
  up to a small numerical tolerance.
