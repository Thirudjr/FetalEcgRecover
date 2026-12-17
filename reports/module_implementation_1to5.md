# Module-Wise Implementation Details (Modules 1–5)

## Module 1 – Data Collection & Preprocessing

**Datasets wired in:** `src/data/ptbxl_dataset.py` (PTB-XL, 500 Hz, 12 leads, 5000 samples/record, stratified folds — fold 10 = test, fold 9 = val), `src/data/chapman_dataset.py` (Chapman-Shaoxing, 10 s @ 500 Hz, 80/10/10 split cached to `records_cache.txt`), `src/data/mimic_iv_ecg_dataset.py` (MIMIC-IV-ECG). All three load raw waveforms via `wfdb.rdsamp`.

**Preprocessing pipeline (per dataset `__getitem__`):**
- Signal loaded as `(seq_length, leads)` then transposed to `(12, 5000)`.
- NaNs defensively zeroed (`np.nan_to_num`); a corrupted record falls back to the adjacent index rather than crashing a batch.
- Per-channel **z-score normalization** (zero mean, unit variance per lead) — no external filtering step is applied in code (resampling/bandpass is assumed done by the source databases at 500 Hz).

**Loader orchestration:** `src/training/train_phase1.py` picks dataset(s) via `--dataset {ptbxl, chapman, mimic, both, all3, dummy}`, concatenates multiple sources with `ConcatDataset`, and exposes `--max_samples` for fast debug runs. A synthetic `src/data/dummy_dataset.py` exists for CPU-only smoke tests when no real data is mounted.

## Module 2 – ECG Input Representation

Implemented inside `src/models/foundation_encoder.py` as **patch embedding**, not a separate preprocessing step:
- `nn.Conv1d(in_channels=12, out_channels=embed_dim=256, kernel_size=50, stride=50)` turns the raw `(B, 12, 5000)` signal into `(B, 256, 100)` — i.e. 100 non-overlapping 100 ms patches (`patch_size=50` @ 500 Hz) per record, each patch becoming one Transformer token after transpose to `(B, 100, 256)`.
- **Positional encoding:** learned embeddings by default (`nn.Parameter` of shape `(1, num_patches, embed_dim)`, `trunc_normal_` init), with a sinusoidal `PositionalEncoding` class kept as a fallback (`learned_pos=False`).

## Module 3 – Self-Supervised Learning (masking)

Implemented in `src/data/masking.py`, `apply_block_masking()`:
- Operates per-lead independently (not one shared mask across all 12 leads) — a masked span in one lead still has visible timing in the others.
- **Contiguous span masking**: random spans of `min_span=2`–`max_span=6` patches are masked per lead until `mask_ratio=0.6` (60%) of that lead's patches are covered.
- **Rescue pass**: if every lead happens to be masked at the same timestep, one random lead is forced back to visible so the model never loses all cross-lead timing information at that point.
- Returns both the zeroed-out `masked_signal` and the binary `mask` (used later to separate masked-region loss from an auxiliary unmasked-region loss).

## Module 4 – Foundation ECG Encoder (ViT/MAE-style Transformer)

Also in `src/models/foundation_encoder.py`, class `FoundationEncoder`:
- **Backbone:** `nn.TransformerEncoder` with 8 pre-norm layers (`norm_first=True`), 8 attention heads (256/8 = 32 dim/head), GELU MLP at 4× width, dropout 0.1 — i.e. a standard ViT/MAE-style encoder, `batch_first=True`.
- **Reconstruction head:** a single `nn.Linear(256, 12*50)` mapping each patch token back to a `(12, 50)` block, reshaped/permuted back to the full `(B, 12, 5000)` signal — matches a "lightweight decoder" MAE design (heavy encoder, cheap head).
- `forward_features()` exposes the pre-head latent `(B, 100, 256)` separately — this is what Module 7's perceptual loss reads from later.
- **Training loop** (`src/training/train_phase1.py`): AdamW (lr 2e-4, weight_decay 0.05, no decay on bias/norm/pos-embed params), cosine LR schedule, gradient clipping at norm 1.0, AMP mixed precision + grad scaler on CUDA, loss = masked-region MSE + `0.5 ×` unmasked-region MSE (the unmasked term prevents the model from collapsing to predicting only the mean). Best checkpoint saved on validation loss to `checkpoints/foundation_encoder_best.pth`.

## Module 5 – Baseline: ECGrecover Dual-Branch U-Net

Re-implemented from scratch in `src/models/ecgrecover_unet.py`, class `ECGrecoverUNet` — intentionally independent of the FoundationEncoder (no shared weights/code):
- **1D (intra-lead) branch:** 4 stages of grouped `Conv1d` (`groups=in_channels=12`) so each lead's temporal features stay independent, channel width doubling each stage (`base_ch_1d=6` → 6×12, 12×12, 24×12, 48×12).
- **2D (inter-lead) branch:** 4 stages of `Conv2d` over the `(lead, time)` plane (input unsqueezed to `(B,1,12,L)`) to capture cross-lead spatial correlation, width doubling from `base_ch_2d=4`.
- **Bottleneck fusion:** 2D branch's lead dimension is flattened into channels and concatenated with the 1D branch's bottleneck, fused by a `Conv1d+BN+LeakyReLU` transition.
- **Decoder:** 4 `ConvTranspose1d` upsampling stages, each fusing with a **lateral skip connection from the 1D encoder branch** (classic U-Net), final `Conv1d` + `Tanh` output projection back to `(B, 12, L)`.
- **Loss** (`src/training/losses.py`, `ecgrecover_loss`): reproduces the paper's Eq. 1, `L = MSE_masked + α·Pearson_masked` (`α=0.1`), plus the same auxiliary unmasked-region MSE term used for the transformer, so both models are optimized under comparable conditions.
- **Training** (`src/training/train_baseline.py`): same data loaders, same masking (`mask_ratio=0.6`, `patch_size=50`), same AdamW/AMP/cosine-schedule setup as Module 4, so the two models are benchmarked under identical conditions — this is what feeds the "benchmark comparison" step in the Stage 1 architecture diagram.
