# BiRAP-Net

**Bidirectional Reading Across Positions for Multimodal Sequence Prediction**

The current implementation uses signed one-step differences, two independently trained readers and equal prediction averaging. It supports audiovisual feeding intensity classification and word-aligned text/audio sentiment regression on frozen features.

[Model](birap/model.py) · [Training and evaluation](birap/run.py) · [Data checks](birap/data.py) · [Reference scores and checkpoint hashes](birap/reference.csv) · [Earlier single-reader study](LEGACY.md)

## Read before pooling

Each branch projects normalized observations to 32 dimensions. For each valid position it concatenates the increments from the previous position and to the next position. A missing neighbor contributes a zero increment. A learned residual injects these signed changes before the modality projections.

- **Self** reads each stream from itself.
- **Cross** reads the other stream in both directions. The local correction reaches queries, keys, values and the receiving residual.
- Each branch pools the updated positions and predicts independently. Feeding averages four-class logits before argmax. MOSEI averages two scalar scores.

The two readers together have 738,056 trainable parameters for feeding and 189,150 for MOSEI. Each task uses its own weights.

## Evaluation protocols and reference results

[Reproduction guide](reproduction/README.md) · [Historical split](feeding/split.csv) · [Later cohort](reproduction/later.csv) · [Group-level checks](reproduction/verify.py) · [Path controls](reproduction/paths.py)

Scores are means ± sample SD over fusion seeds 25, 42 and 3407. Each seed uses the same selected feeding checkpoints across both recording periods.

| Evaluation | Test clips or utterances | Metric | Mean ± SD |
| --- | ---: | --- | ---: |
| AV-FFIA · group-disjoint encoder · historical | 1,358 | Macro-F1 (%) ↑ | 55.47 ± 1.29 |
| AV-FFIA · group-disjoint encoder · later | 4,175 | Macro-F1 (%) ↑ | 40.36 ± 2.07 |
| AV-FFIA · original encoder · historical | 1,358 | Macro-F1 (%) ↑ | 78.22 ± 1.60 |
| AV-FFIA · original encoder · later | 4,175 | Macro-F1 (%) ↑ | 42.47 ± 1.35 |
| CMU-MOSEI · shared text and speech features | 4,643 | MAE ↓ | 0.6032 ± 0.0040 |

Both feeding protocols separate recording groups for the fusion heads. For group-disjoint evaluation we train one encoder from scratch on the 24 training groups, select it using eight validation groups and freeze it. Earlier results on the evaluation cohorts informed design choices including equal averaging. The group-disjoint experiment retrospectively evaluates the fixed design. The original encoder supports comparisons on shared frozen features. Its reconstructed split overlaps in part with fusion validation and historical evaluation. See the [protocol notes](reproduction/README.md) for scope and counts.

Run `python reproduction/verify.py` from the repository root to reproduce the feeding macro scores and paired intervals from aggregate counts using NumPy only. The original [checkpoint index](birap/reference.csv) covers the original encoder and MOSEI. The [group-disjoint index](reproduction/selected.csv) records selected epochs and SHA-256 digests. No trained parameters are included.

## Quick check

Run from the repository root with Python 3.10+ and an appropriate PyTorch build.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m birap.run --help
```

The tests exercise signed boundaries, masked padding, parameter counts, forward and backward passes, averaging, checkpoint loading and split checks on synthetic CPU inputs. They require no dataset downloads.

## Frozen inputs

The repository provides fusion code and aggregate results. Obtain the datasets, encoders and feature caches separately. Trained parameters, per-example predictions and raw media are excluded.

**Feeding.** Use [the feature extraction function](feeding/model.py) with a frozen encoder in evaluation mode. Each two-second clip has 16 acoustic vectors of width 256, 20 frame vectors of width 768 and their timestamps in seconds. The class order is none, weak, medium, strong.

- For fitting, supply `train_*.pt` and `val_*.pt` shards with ordered `indices` and `tensors=(audio, video, audio_seconds, video_seconds, labels)`. The loader compares indices and labels against [split.csv](feeding/split.csv). Historical `test_*.pt` shards in this format are also accepted with `--cache`.
- For evaluation with `--groups`, supply one directory per period with one PyTorch dictionary per recording group. Fields are `a` [N,16,256], `v` [N,20,768], `at` [N,16], `vt` [N,20], `y` [N] (int64), `ids` (unique clip identifiers) and `group` (date/session). Historical identifiers end with the class directory and a file stem ending in the clip number, e.g. `none/19_video_1.mp4`. Match later shards to [later.csv](reproduction/later.csv) by recording, phase and clip number. The loader checks group separation and total coverage of 28 groups and 4,175 clips. Use floating point features and timestamps.

**MOSEI.** Prepare the aligned [MulT release](https://github.com/yaohungt/Multimodal-Transformer) with the existing preprocessing script. It checks the source digest, separates source videos, applies a shared valid-word mask and standardizes the 300 text and 74 acoustic dimensions using training positions.

```bash
python -m sentiment.prepare /path/to/mosei_senti_data.pkl cache/mosei.pt
```

## Fit the readers

```bash
python -m birap.run train feeding --cache cache/feeding --runs runs --device cuda
python -m birap.run train mosei --cache cache/mosei.pt --runs runs --device cuda
```

The defaults fit both readers at all three seeds using AdamW, weight decay 0.0001 and batch size 128. For feeding, cross-entropy training runs 40 epochs at 0.002. Selection retains the first maximum validation Macro-F1. MOSEI uses absolute error plus two unimodal losses weighted 0.25 each, learning rate 0.001, gradient clipping at 5, an initial validation pass and up to 20 epochs with patience five on validation MAE.

Use `--seeds 25` for one seed or `--device cpu` without a GPU. Changing `--epochs`, `--lr` or `--batch` changes the training protocol. Use `--mode point` for the matched control that sends two copies of the current embedding through the residual. Select the same mode for evaluation.

Each reader writes `history.csv` and `best.pt` under `runs/TASK/seed_SEED/MODE/full/BRANCH/`. The parent directory holds a selection manifest with epochs and file digests. Use fresh run directories to avoid overwriting checkpoint files.

## Score fixed weights

```bash
python -m birap.run evaluate feeding --runs runs --groups cache/historical --split test --output runs/historical
python -m birap.run evaluate feeding --runs runs --groups cache/later --split later --output runs/later
python -m birap.run evaluate mosei --runs runs --cache cache/mosei.pt --split test --output runs/mosei_test
```

Use a new output folder for each evaluation. It contains per-seed branch and averaged predictions with identifiers, labels and groups, checkpoint digests, metrics, a summary and feeding confusion matrices (rows are true labels). Macro-F1 and accuracy in the files are fractions. The table above reports percentages. Each metric is computed separately for each seed before averaging. MOSEI polarity accuracy excludes zero ratings.

To compare local evaluation outputs with the reported three-seed results, run

```bash
python -m birap.verify feeding test runs/historical
python -m birap.verify feeding later runs/later
python -m birap.verify mosei test runs/mosei_test
```

The verifier checks sample alignment across seeds, prediction averaging and the primary scores against the saved reference rows with absolute tolerance 0.000001. A fresh fit can vary with hardware and software versions. Reference SHA-256 values identify the original checkpoint files.

## Verification scope

The release was checked locally against the original twelve branch checkpoints. All feeding class predictions matched the archived replay and MOSEI scores matched per utterance. A one-epoch training check for seed 25 reproduced the original loss and validation metrics for both readers on both tasks. Full training from scratch was not repeated for this software check.

The [legacy documentation](LEGACY.md) covers the original single-reader experiments and the existing CPU evidence verifiers. Their historical use of BiRAP-Net refers to Cross without differences. The dual-reader entry point is `python -m birap.run`.
