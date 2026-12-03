# BiRAP-Net: Bidirectional Reading Across Positions for Multimodal Sequence Prediction

A fusion head updates each valid temporal position before taking the two stream means. BiRAP-Net reads keys and values from the other stream. Self uses the same temporal resolution and reads its own stream. Bins averages the inputs into four temporal bins before applying bidirectional reading. The two tasks use separate heads and checkpoints.

## Verify the paper results

From the repository root with Python 3 and NumPy installed:

```bash
python verify_results.py
```

This CPU command checks the estimates and paired intervals against the archived experiment tables. It covers the historical feeding test, the pooled later recordings and each later date (BiRAP-Net minus Self, Bins and adapted ACAF-Net), and the word-aligned MOSEI test (BiRAP-Net minus Self, Bins, adapted MMML and adapted FUSE-Net). For the fixed-checkpoint validation intervention it also recovers the original 342 rescues and 214 harms in 4,335 clip–seed decisions. Feeding differences use Macro-F1 percentage points. Sentiment differences use absolute-error units. See [the statistical inputs](evidence/) and [the paired calculations](verify_results.py).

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

## Interpret and reproduce the figures

- [Fixed-checkpoint intervention](feeding/intervention.py) applies donor read weights to the recipient's values while preserving its residual state and prediction head.
- `python plot_position_reads.py` recreates Fig. 3 from the four archived read matrices.
- `python plot_additions.py` recreates Figs. 4, 12 and 13. `python plot_visual_evidence.py` recreates Figs. 9, 14 and 21. The plotting commands write PDFs to `figures/`.
- For the estimates in Fig. 12 and Supplementary Table V, recordings and all three matched seeds contribute to each paired draw. Sampling for the pooled later cohort is stratified by date. MOSEI intervals resample source videos. The donor restoration uses its own validation recording-group draws.
- The supplied artefacts cover fusion from cached features, figure data and statistical verification. Raw recordings, third-party encoder weights and trained study checkpoints are separate inputs. The recording-disjoint feeding split is verified at fusion-head fitting. Complete historical encoder-training manifests were unavailable.

## Comparison methods

[ACAF-Net](https://doi.org/10.3390/ani15152245) was implemented from its published fusion equations on shared features. See [the adapted fusion head](feeding/acaf.py). For sentiment the comparison used single-utterance MMML on cached text/acoustic features and the text/acoustic adaptation of three-stream FUSE-Net. Source references for those comparisons are [MMML at f558b1a](https://github.com/zehuiwu/MMML/tree/f558b1aaef82047fed675dc2c859c59c74bfcfd8) and [FUSE-Net at 1235aa4](https://github.com/jyizheng/FUSE-Net/tree/1235aa416f319dd02571970b0333022069ba3b82). Their adapted comparison statistics are bundled in evidence. Obtain external implementations and datasets from their respective distributors under the applicable terms.
