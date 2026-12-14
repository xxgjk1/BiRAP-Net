# Archived single-reader experiments (v85)

This record uses the historical name BiRAP-Net for Cross without differences. For the complete dual-reader model see [the current release](README.md).

A fusion head updates each valid temporal position before taking the two stream means. BiRAP-Net reads keys and values from the other stream. Self uses the same temporal resolution and reads its own stream. Bins averages the inputs into four temporal bins before applying bidirectional reading. The two tasks use separate heads and checkpoints. A fourth comparison, [single query](SINGLE_QUERY.md), uses one query per direction while retaining all valid source positions.

## CPU verification

Use Python 3.10 and NumPy 1.26.4 to reproduce the checked environment. From the repository root run

```sh
python -B verify_results.py
```

This reads the packaged evidence, checks the original contrasts and the validation intervention, then calls the single-query verifier. The last line on success is `All single-query checks passed.` For the four primary heads, cost checks and per-date analyses alone, run `python -B verify_single_query.py`. Both entry points run on CPU with NumPy and the Python standard library. Use normal Python mode with assertions enabled.

The first method in each contrast is the minuend. Positive Macro-F1 differences are favorable on feeding, and negative MAE differences are favorable on CMU-MOSEI. Seed order is 25, 42, 3407. Paired intervals condition on the fitted heads. All three primary BiRAP-Net minus single-query intervals include zero. The study specified no equivalence margin.

| Evidence | Calculation |
| --- | --- |
| Table I | Means and sample SDs for Bins, Self, single query and BiRAP-Net. Five differences and percentile intervals per cohort, including single query minus Bins and BiRAP-Net minus single query. |
| Supplementary Table V | Recording-level Macro-F1, seed-level changes and paired intervals for historical feeding, the later cohort pooled within date strata, and June 27, 28 and 29 individually. The original verifier also checks the ACAF-Net contrasts. |
| Supplementary Table VI | Per-seed MOSEI MAE and paired differences for the four heads. Archived MMML and FUSE-Net adaptations use the original source-video index and paired absolute-error differences. |
| Cost | The single-query verifier checks analytic MACs against saved traces and recomputes median latency from twelve saved timing blocks. BiRAP-Net and Self have a separate timing series in `evidence/fullres_self_control_v1/`. |
| Fixed-checkpoint intervention | The original verifier reconstructs the cross-recording donor permutation and 2,000 paired group draws. Restoring each clip's own weights yields +4.57 Macro-F1 points, 342 corrections and 214 new errors in 4,335 clip–seed decisions. |

The CPU checks use the saved predictions or sufficient statistics described in [the single-query protocol](SINGLE_QUERY.md). The historical 8.79-point comparison with the local U-FFIA system changes encoders and fusion. It is separate from the comparisons on shared features. The historical encoder training manifest remains incomplete.

## Files and scope

- `single_query.py` contains both portable PyTorch definitions and imports the two archived base classes in `evidence/`. The statistical checks do not load these models.
- `evidence/global_guided_pool_v1/` holds the added protocols, anonymized recording and source-video summaries, archived scores, contrasts, costs and checkpoint audit. The other evidence directories retain the earlier controls, adaptations and diagnostic records.
- The included graphic is `figures/position_reads_locked_checkpoints.pdf`. Its archived four-head means, example metadata and selected checkpoint hashes are in `evidence/figure3_weights.npz` and `evidence/figure3_sample.json`. The example is indexed by its row in the fixed test order. Each matrix is scaled by its source length and displayed using a shared power normalization with exponent 0.52. To redraw this graphic, install Matplotlib and run `python plot_position_reads.py`.
- `collect_review_inputs.py` and `export_single_query.py` are optional tools for custodians of the original experiment archives. They require the original data layout and write derived evidence files. Reviewers can run the CPU verification directly on the extracted materials.

This archive supports verification of reported statistics. The raw recordings, utterance content, feature caches and trained weights remain with the original data and experiment custodians.

## Run the fusion heads

Install the packages in `requirements.txt` in a Python 3.10+ environment. Select the appropriate PyTorch build for your hardware. Run `python check_models.py` for a synthetic CPU forward/backward check of both tasks and all three controls. Synthetic features are used only for this implementation check.

**Feeding.** The archived model and feature-extraction function are in [feeding/model.py](feeding/model.py). Inputs per two-second clip are 16 acoustic positions of width 256 and 20 visual positions of width 768, with timestamps in seconds. The fitting entry point accepts the study's frozen feature shards. Each `train_*.pt` or `val_*.pt` is a PyTorch dictionary with ordered `indices` and a five-tensor `tensors` sequence (audio, video, audio timestamps, video timestamps, integer labels). The loader checks the indices and labels against [the recording-disjoint split](feeding/split.csv). The audio and video masks are unnecessary for these fixed-length clips. The source encoder and recordings must be obtained separately.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m feeding.train --cache /path/to/feature-shards --out runs/feeding --device cuda
```

**Sentiment.** Use the word-aligned `mosei_senti_data.pkl` release from the [MulT project](https://github.com/yaohungt/Multimodal-Transformer). Preparation checks the archived SHA-256, reconstructs the valid-position masks, checks disjoint source videos and estimates normalization on training positions only. Use a fresh output directory for each training command.

```bash
python -m sentiment.prepare /path/to/mosei_senti_data.pkl cache/mosei.pt
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m sentiment.train --cache cache/mosei.pt --out runs/sentiment --device cuda
```

Both training commands support `--device cpu` and select checkpoints on validation only. They write per-seed best and latest checkpoints and a training-history CSV. The release preserves the research model and fitting routines and adds portable cache loaders. The feeding and sentiment heads use 299,396 and 66,543 parameters respectively. Both tasks use four attention heads, AdamW, batch size 128, and seeds 25, 42 and 3407. Feeding selects the first maximum validation Macro-F1 over 40 epochs at learning rate 0.002. Sentiment selects the minimum validation MAE at learning rate 0.001 with a 20-epoch limit and patience five. The complete reported results were obtained in the original study environment. The archived numerical checks work independently of a new training run.

The training commands above cover the original BiRAP-Net, Self and Bins comparisons. The single-query release provides [model definitions](single_query.py), [protocol and selected epochs](SINGLE_QUERY.md), and [CPU verification](verify_single_query.py). The fixed-checkpoint intervention is implemented in [feeding/intervention.py](feeding/intervention.py).

## Reproduce the figures

Run these commands in order with Matplotlib installed.

```sh
python -B plot_position_reads.py
python -B plot_additions.py
python -B plot_visual_evidence.py
python -B query_figures/plot_query_figures.py figures
```

The final command updates the earlier date and latency plots with the single-query comparison. It also creates the per-class and per-seed panels.
The script reads the single-query evidence above, the earlier Self benchmark and the archived two-decimal contrasts for Bins, Self and adapted ACAF-Net in query_figures/prior_pairs.csv. These earlier contrasts are checked against recording-group resampling by verify_results.py. The plots use NumPy and Matplotlib. Times refer to cached features. The two benchmark sessions have separate BiRAP-Net references.

## Comparison methods

[ACAF-Net](https://doi.org/10.3390/ani15152245) was implemented from its published fusion equations on shared features. See [the adapted fusion head](feeding/acaf.py). For sentiment the comparison used single-utterance MMML on cached text/acoustic features and the text/acoustic adaptation of three-stream FUSE-Net. Source references for those comparisons are [MMML at f558b1a](https://github.com/zehuiwu/MMML/tree/f558b1aaef82047fed675dc2c859c59c74bfcfd8) and [FUSE-Net at 1235aa4](https://github.com/jyizheng/FUSE-Net/tree/1235aa416f319dd02571970b0333022069ba3b82). Their adapted comparison statistics are bundled in evidence. Obtain external implementations and datasets from their respective distributors under the applicable terms.
