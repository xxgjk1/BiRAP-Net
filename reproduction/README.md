# Reproducing the feeding comparisons

## Check the reported scores

Run the following from the repository root with Python 3.10+ and NumPy. The reference environment used NumPy 1.26.4.

~~~bash
python reproduction/verify.py
~~~

The script checks the four splits, recording membership, label totals, all per-seed score rows and paired Macro-F1 intervals. A mismatch stops the check. Each file uses the same class order (none, weak, medium, strong).

| Input | Meaning |
| --- | --- |
| [Historical clips](../feeding/split.csv) | 4,301 training, 1,445 validation and 1,358 test pairs in 24, 8 and 8 recording groups on June 19–22, 2022 |
| [Later clips](later.csv) | 4,175 pairs in 9, 10 and 9 groups on June 27, 28 and 29 |
| [Encoder validation](encoder_validation.csv) and [selected checkpoints](selected.csv) | Validation history and digests for the group-disjoint experiment. The encoder accuracy and F1 columns are fractions. |
| [Counts](counts.csv) | Four-by-four confusion matrices per encoder, split, method, recording group and seed. Column nij counts true class i predicted as j, indexed from zero. |
| [Scores](scores.csv) and [paired comparisons](paired.csv) | Classification scores in percent, full-model gaps in percentage points. Each gap is computed before rounding. |
| [Ranking](ranking.csv) | AUROC and average precision by date and seed, plus results pooled across dates. Both are fractions. |

Obtain [AV-FFIA and the U-FFIA implementation](https://github.com/FishMaster93/U-FFIA) separately. Match audio and video by date, full session ID, phase and numeric clip suffix. For example, the group includes both the date and AM or PM session identifier with its numeric suffix. Keep all levels in the same recording together. The two manifests specify the seven-date cohort. The remaining dates in the broader dataset are outside this evaluation. The later manifest is independent of the historical training indices.

## Two frozen feature sets

**Group-disjoint encoder.** Initialize the four-class U-FFIA encoder from scratch. Set the Python, NumPy and PyTorch seeds to 25, disable cuDNN benchmarking, enable deterministic cuDNN operations. Use a 64 kHz mono waveform of 128,000 samples, FFT length 2,048, hop 1,024 and 128 mel bins. Select 20 frames using integer indices from `np.linspace(0, n_frames - 1, 20, dtype=int)`. Convert to RGB and resize to 224 × 224 with bilinear interpolation. For encoder training and validation use the frame mean divided by 255. Preserve frame-level inputs for subsequent feature extraction.

Train for 30 epochs with Adam, learning rate 0.0001 and cross-entropy. Permute the training indices each epoch. Use batches of 20 and drop the last incomplete batch. Sample one modality mode per batch (both 0.50, video 0.25, audio 0.25). Training used CUDA bfloat16 autocast. Evaluate all validation clips with both modalities in FP32 and select the first maximum in validation accuracy (epoch 14). The three fusion seeds share this single encoder.

**Original encoder.** The original encoder is fixed for the shared-feature comparisons. Reconstructing its split using the current loader and seed 25 gives 1,723 training clips, including 342 from fusion validation and 311 from historical test. The reconstructed validation split intersects these sets by 527 and 502 clips. Neither reconstruction includes later dates. These counts characterize the reconstruction. Use the group-disjoint rows for the separated encoder evaluation.

## Features and readers

Freeze the selected network and call [feeding.model.encode](../feeding/model.py) in evaluation mode. Supply mono waveforms, 20 RGB frames per clip in the original 0–255 range, and frame indices divided by frame rate. The result has 16 × 256 acoustic features, 20 × 768 visual features and two time arrays in seconds. Keep separate caches and run directories for each encoder. The [root instructions](../README.md) describe the shard schema, fitting and evaluation commands. The upstream encoder and local feature caches are required for a fresh training run.

For each seed, fit Self and Cross independently using AdamW, learning rate 0.002, weight decay 0.0001, batch size 128 and 40 epochs. Pick the earliest validation Macro-F1 maximum separately per reader. Average the two four-class logit vectors elementwise, then take the argmax. Score historical and later clips with the same selected weights.

- BiRAP-Net uses the full signed correction. Self and Cross report the two fitted branches separately. Pointwise uses `--mode point` and independently trained readers.
- [FeedingReader](paths.py) has the state layout of `birap.model.Reader`. For the retrained QK and VR controls, instantiate each branch with `paths="qk"` or `paths="vr"` before fitting and keep the matching route throughout validation and evaluation. Use separate checkpoint destinations. A state dict alone does not encode the path choice.
- For NoV, load each full model branch and pass `paths="qkr"` at inference. This leaves Q, K and the receiver residual corrected and uses the uncorrected projection for V. Average both branches as above. For a fixed-weight comparison, the same reader can evaluate both conditions.

~~~python
from reproduction.paths import FeedingReader

def compare_values(branch, trained_state, batch):
    import torch
    net = FeedingReader(branch)
    net.load_state_dict(trained_state, strict=True)
    net.to(batch["a"].device).eval()
    with torch.inference_mode():
        return net(batch), net(batch, paths="qkr")
~~~

Adapted ACAF-Net uses temporal means of the shared frozen feature streams. Its fusion head uses the 40-epoch feeding budget. U-FFIA uses its native fusion inputs and head, AdamW at 0.0001, batch size 256, up to 40 epochs and patience 10 on validation Macro-F1. The counts allow comparison with those systems without re-training them.

## Statistical checks

Pool confusion counts across clips separately for each fitted seed. Compute F1 over the four fixed classes, assigning zero to an undefined class score, then take the mean and sample SD across seeds. For paired intervals, restart `np.random.default_rng(20261201)` per evaluation split. Draw 5,000 group samples with replacement, stratifying the later cohort by date. Share each draw across methods and seeds. The interval is the 2.5th–97.5th percentile of the seed-averaged paired differences, conditional on the fitted models. The nine date-by-seed comparisons describe directional consistency.

Use the inactivity logit minus the highest of the three feeding logits as the ranking score. Apply `roc_auc_score` and `average_precision_score` with inactivity as the positive label. Compute each pooled score on all 4,175 clips, including 820 positives. The verifier summarizes stored ranking statistics. Recomputing ranks from scratch needs continuous outputs, which cannot be recovered from confusion counts.

## Result map

| Analysis | Reproduction entry |
| --- | --- |
| Feeding systems and date effects | `scores.csv`, `counts.csv` and `paired.csv` |
| Class F1 and recall | Pool the corresponding rows and columns of each matrix before taking seed means |
| Single readers, Pointwise and QK / VR | `paths.py`, `../birap/model.py`, the per-group counts and the per-seed scores |
| Fixed-weight V intervention and inactivity | `NoV` in `counts.csv` and `ranking.csv` |
| MOSEI headline results | `../birap/reference.csv`, `../sentiment/prepare.py` and `../birap/run.py` |

This release provides split identifiers, numerical summaries, selected checkpoint digests, fusion implementations and verification code. It excludes manuscripts, recordings, feature tensors, trained weights and individual predictions. The group-level verifier does not repeat training or regenerate every diagnostic figure.
