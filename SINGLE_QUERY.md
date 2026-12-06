# Single-query comparison

## Read and pooling order

For each head, let the query set contain the valid receiving positions. In BiRAP-Net, averaging the residual updates gives each projected source value the mean of its read weights over these positions (Eq. 5). The output projection is shared across positions. This identity concerns the coefficients inside the pooled update, before the final prediction network.

The comparison replaces all receiving queries in a direction by one query from the mean of the valid projected receiving features. It drops the receiving position code and retains every valid source position. The keys include the source position code and the values use the projected features alone. The two reads run in parallel. Each of the four heads normalizes its scores over the valid source axis. The output projection combines heads, and the resulting message is added to the receiving mean. A single softmax at the mean query can yield different coefficients from the average of many softmax rows. The earlier clip-mean-query variant retained a different position code for each query.

The portable classes in `single_query.py` inherit the archived task heads. They use PyTorch and the Python import path from the extracted directory. The statistical checks are independent of PyTorch.

| Constructor | Inputs and outputs |
| --- | --- |
| `GuidedPool()` | Audio [B,16,256], video [B,20,768], audio seconds [B,16] and video seconds [B,20]. Width 128. Returns four logits. With `return_weights=True` it also returns [B,4,1,20] for audio reading video and [B,4,1,16] in the opposite direction. |
| `GuidedFusion("guided_pool")` | Dictionary with word-aligned text `t` [B,T,300], audio `a` [B,T,74] and Boolean valid masks `tm`, `am` [B,T]. Width 64. Returns one score per utterance. The same message is added at each receiving position before the masked mean. Masked source positions have zero weight. |

## Fitting and evaluation records

Each comparison reused the original split, frozen features, initial parameter tensors, training loop, validation rule and seeds. The archived fit drivers checked equal initial tensors within each task. The fitted checkpoints were selected separately. AdamW used weight decay 0.0001 and batches of 128. All reported scores come from existing runs.

| Task | Selection | Single-query epochs for seeds 25, 42, 3407 |
| --- | --- | --- |
| Feeding | Train on 4,301 clips in 24 recording groups. Select the earliest maximum four-class Macro-F1 on 1,445 clips in eight other groups. Cross-entropy, 40 epochs, learning rate 0.002. | 3, 4, 2 |
| CMU-MOSEI | 16,265 training and 1,869 validation utterances with source-video separation. Main L1 plus 0.25 times each unimodal L1. Learning rate 0.001, gradient norm limit 5, validation MAE checked from epoch zero through at most 20 training epochs, patience five. | 5, 7, 3 |

Bins averages the feeding features and timestamps in four half-second bins. On MOSEI it assigns valid positions by normalized midpoint rank to four bins within each stream. BiRAP-Net and Self retain the original positions. Self reads within each stream. The feeding evaluation cohorts have been used in earlier studies. Their recording splits govern head fitting on frozen features. Exposure during encoder training is unresolved.

## Sufficient statistics and interval calculation

All files below are relative to `evidence/global_guided_pool_v1/`. Archived method keys are `dense` (BiRAP-Net), `guided_pool` (single query), `fixed4` (Bins) and `self_read` (Self). The seed axis follows 25, 42, 3407.

- `feeding_groups.npz` stores the validation, historical test and later cohorts as `val`, `test` and `later`. Axes are recording, method (dense, guided_pool, fixed4), seed, true class and predicted class. Classes are none, weak, medium and strong. Date strata are in `dates`. For test and later, the verifier matches the dense and fixed4 counts to the earlier group archives, then reads the corresponding Self counts. The test has 1,358 clips in eight groups. The later dates contain 1,201, 1,350 and 1,624 clips in 9, 10 and 9 groups.
- `mosei_groups.npz` contains `count` and `nonzero_count` for 675 source videos covering 4,643 utterances. Arrays `absolute_error` and `polarity_correct` hold sums by method, seed and video. The fourth method is Self. Polarity excludes neutral targets and uses the strictly positive score threshold. Group sums preserve the original utterance weighting. Individual MAEs used float32. Paired losses use float64, so the absolute tolerance is 0.0000002 for the original MAEs and 0.00000001 for paired results.
- Feeding `by_seed.csv`, `summary.csv`, `flips.csv`, `paired.csv` and MOSEI `mosei/per_seed.csv`, `mosei/summary.csv`, `mosei/paired.csv` retain full precision. Subtract unrounded results. The flip totals count clip–seed decisions. The verifier checks net flips against the diagonal counts. The data do not identify the clips responsible for a given change.
- `verify_single_query.py` follows the archived `analysis.py` and `mosei_stats.py`. Reset NumPy's default RNG to 20261201 for each scope. For each of 5,000 paired draws, use uniform multinomial group counts with replacement, shared over methods and seeds. On pooled later feeding, draw groups separately in each observed date, preserving the number per date. Sum the sampled confusion matrices before computing each seed's Macro-F1. A zero denominator contributes zero for that class. Average over the four fixed classes and three seeds. On MOSEI divide the sampled error totals by the sampled utterance count. Averaging the three paired differences commutes with this aggregation. The 2.5th and 97.5th percentiles give pointwise intervals. Daily comparisons are descriptive and unadjusted for multiplicity.
- The original validation weight-restoration analysis uses a separate procedure. Its RNG starts at 25 and advances through the donor permutation before 2,000 group draws. The validation results in the added single-query comparison follow the 5,000-draw protocol above.

## Verification boundaries

The export audit read the original selected files on CPU. For each task, seed and method (BiRAP-Net, single query, Bins), it checked the checkpoint SHA-256 and selected epoch against the locks and validation histories. It compared state names, shapes and dtypes. For validation it matched cache indices, labels, recording codes and saved decisions. For historical and later feeding it checked both prediction archives against the manifests, ordered clip IDs, labels, selection-lock digests and dense decisions. MOSEI checks covered utterance IDs, labels, video groups and previously archived dense and four-bin predictions across seeds. The package retains checkpoint fingerprints and the results of these checks in `audit.json`. The portable audit verifies the hashes of the derived files. Rechecking the private identifiers and weight files themselves requires the original archives and PyTorch. The custodian command is `python export_single_query.py EXPERIMENT_ROOT`.

The cost files `feeding_cost.json` and `mosei_cost.json` contain the dedicated BiRAP-Net and single-query benchmark. With stream lengths m and n and width d, the bidirectional attention projections and products cost 4(m+n)d² + 4mnd MACs for BiRAP-Net and [2(m+n)+4]d² + 2(m+n)d for single query. Both include the same input projections and classifier in the reported totals. MOSEI uses padded lengths 50 and includes both auxiliary projections in this trace. The benchmark used seed 25, a resident FP32 validation batch of 128 on an RTX 3090, 40 warm-up forwards and twelve alternating blocks of 40 forwards. The CPU check reduces the saved timings and traces without invoking GPU kernels. The earlier BiRAP-Net versus Self benchmark used a separate timing run.
