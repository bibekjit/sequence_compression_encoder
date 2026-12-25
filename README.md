# Sequence Compression Encoder (`CustCompression`)

A standalone, position-aware, stride-elastic sequence compression layer for Transformer encoders. Placed directly after the token embedding layer, `CustCompression` learns sliding-window local positional structure and compresses input sequences by $2\times$–$4\times$ before self-attention—matching or outperforming full-length positional encoding baselines across 6 NLP benchmarks while delivering **$2.0\times$–$5.1\times$ wall-clock training speedups**, **$46\%$–$80\%$ lower peak GPU VRAM**, strong **zero-shot $8\times$ length extrapolation**, and **lossless zero-shot stride switching** at inference time.

---

## Standalone Layer Usage

`CustCompression` in `base_layers.py` depends only on PyTorch and is completely independent of the custom tokenizer, `spaCy` preprocessing, or classification harness used for paper reproduction.

```python
import torch
from base_layers import CustCompression

layer = CustCompression(d_model=256, kernel_size=8, stride=4)

x = torch.randn(16, 512, 256)              # (batch, seq_len, d_model)
pad_mask = torch.zeros(16, 512, dtype=torch.bool)  # True where padded

compressed_x, compressed_mask = layer(x, mask=pad_mask)
# compressed_x: (16, 127, 256), compressed_mask: (16, 127)
```

---

## What Is Compared & Variants Tested

All models share the same 6-layer Transformer encoder backbone ($d_{\text{model}}=256$, $4$ attention heads, $d_{\text{ff}}=1024$, factorized token embeddings, masked mean pooling, ~7.33M–7.47M parameters).

### 1. Full-Length Positional Encoding Baselines (Sequence Length $L$)
* **`PosEmb`** — Fixed sinusoidal absolute positional encoding added to token embeddings.
* **`NoPE`** — No positional encoding (uncompressed attention baseline).
* **`RoPE`** — Rotary Position Embeddings applied to queries and keys in every layer.
* **`ALiBi`** — Attention with Linear Biases added to attention logits.
* **`CABLE`** — Context-Aware Biases for Length Extrapolation.

### 2. `CustCompression` Variants (Compressed Sequence Length $\lfloor(L-K)/S\rfloor + 1$, $+1.8\%$ Params)
* **`CUST_K4S2`** — Window size $K=4$, stride $S=2$ ($\approx 2\times$ compression).
* **`CUST_K8S2`** — Window size $K=8$, stride $S=2$ ($\approx 2\times$ compression, wider local context).
* **`CUST_K8S4`** — Window size $K=8$, stride $S=4$ ($\approx 4\times$ compression).

### 3. Compression Baselines & Component Ablations (`ablation.py`)
* **`Avg`** (`AvgPool1dCompression`) — Mask-aware 1D average pooling with matched $(K, S)$.
* **`Conv`** (`Conv1dCompression`) — Mask-aware strided 1D convolution with matched $(K, S)$.
* **`Cust_PW`** — `CustCompression` without learnable intra-window positional weights (`use_pos=False`).
* **`Cust_WO`** — `CustCompression` without the content-gating window output projection (`use_win_out=False`).

---

## Experimental Results

All raw per-seed JSON logs are stored in `results/<dataset>/`.

### 1. Main 6-Dataset Benchmark (3-Seed Mean ± SD Accuracy %, Seeds `{0, 42, 101}`)

| Model | Amazon ($L=256$) | IMDB ($L=512$) | News20 ($L=256$) | SNLI ($L=256$) | Yahoo ($L=256$) | Yelp ($L=512$) | **6-DS Mean Acc** | **6-DS Macro F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PosEmb** | 44.48 ± 0.20 | 82.67 ± 0.20 | 41.98 ± 1.26 | 68.27 ± 2.56 | 66.72 ± 0.06 | 51.83 ± 0.04 | 59.32 | 58.86 |
| **NoPE** | 45.94 ± 0.45 | 84.42 ± 0.28 | 49.63 ± 0.37 | 64.14 ± 0.18 | 66.25 ± 0.11 | 53.61 ± 0.31 | 60.66 | 60.27 |
| **RoPE** | 46.49 ± 0.26 | 84.82 ± 0.40 | 48.86 ± 0.21 | **68.71 ± 2.56** | 67.82 ± 0.13 | 53.95 ± 0.14 | 61.77 | 61.37 |
| **ALiBi** | 47.80 ± 0.39 | 85.29 ± 0.32 | 49.25 ± 0.24 | 65.89 ± 0.19 | 67.68 ± 0.09 | 54.88 ± 0.18 | 61.80 | 61.47 |
| **CABLE** | **49.12 ± 0.12** | 85.75 ± 0.14 | 48.90 ± 0.41 | 63.47 ± 0.54 | **67.85 ± 0.16** | 55.57 ± 0.05 | 61.78 | 61.42 |
| **CUST_K4S2** | 48.35 ± 0.32 | 84.91 ± 1.18 | 50.63 ± 1.33 | 65.94 ± 0.92 | 67.15 ± 0.16 | **56.10 ± 0.34** | **62.18** | **61.66** |
| **CUST_K8S2** | 48.16 ± 0.47 | 85.18 ± 1.48 | 50.44 ± 0.07 | 65.09 ± 0.35 | 67.16 ± 0.19 | 55.75 ± 0.42 | 61.96 | 61.45 |
| **CUST_K8S4** | 47.59 ± 0.12 | **86.74 ± 0.19** | **51.24 ± 0.17** | 64.72 ± 0.76 | 67.06 ± 0.59 | 55.25 ± 0.36 | 62.10 | 61.64 |

All three `CUST` configurations rank top-3 overall across the 6 datasets.

---

### 2. Hardware Efficiency (NVIDIA RTX 2000 Ada, FP32)

| Model | Params (Yelp) | Speedup vs. NoPE ($L=256$, BS=64) | Peak VRAM ($L=256$, BS=64) | Speedup vs. NoPE ($L=512$, BS=64) | Peak VRAM ($L=512$, BS=64) | VRAM vs. NoPE ($L=512$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PosEmb** | 7.46M | 1.00× | 2.65 GB | 1.01× | 6.91 GB | 0.0% |
| **NoPE** | 7.33M | 1.00× | 2.65 GB | 1.00× | 6.91 GB | 0.0% |
| **RoPE** | 7.33M | 0.83× | 2.65 GB | 0.85× | 6.91 GB | 0.0% |
| **ALiBi** | 7.33M | 0.97× | 2.65 GB | 0.96× | 6.91 GB | 0.0% |
| **CABLE** | 7.35M | 0.78× | 3.42 GB | 0.71× | 10.41 GB | +50.6% |
| **CUST_K4S2** | 7.47M | 2.18× | 1.28 GB | 2.35× | 2.88 GB | **−58.3%** |
| **CUST_K8S2** | 7.47M | 2.09× | 1.36 GB | 2.26× | 3.05 GB | **−55.9%** |
| **CUST_K8S4** | 7.47M | **3.97×** | **0.69 GB** | **5.11×** | **1.40 GB** | **−79.7%** |

At $L=512$, `CUST_K8S4` runs up to **$5.14\times$ faster than `NoPE`** (IMDB, BS=32) and **$7.2\times$ faster than `CABLE`** while cutting peak VRAM by **$79.7\%$ vs. `NoPE`** and **$86.6\%$ vs. `CABLE`**.

---

### 3. Zero-Shot $8\times$ Length Extrapolation — F1 Score (%) (Trained at $L=64$, Seed 0)

| Model | IMDB $L=64$ | IMDB $L=128$ | IMDB $L=256$ | IMDB $L=512$ | Yelp $L=64$ | Yelp $L=128$ | Yelp $L=256$ | Yelp $L=512$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PosEmb\*** | 69.80 | 67.07 | 45.81 | 43.00 | 43.53 | 42.90 | 43.28 | 43.27 |
| **NoPE** | 72.96 | 76.53 | 79.15 | 80.99 | 44.44 | 48.27 | 50.22 | 50.93 |
| **RoPE** | 72.79 | 77.24 | 80.49 | 82.60 | 44.83 | 48.58 | 50.76 | 51.59 |
| **ALiBi** | 69.67 | 73.29 | 76.18 | 77.99 | 44.97 | 48.93 | 50.97 | 51.97 |
| **CABLE** | 72.60 | 76.31 | 79.09 | 80.64 | **46.23** | **50.19** | 52.25 | 53.01 |
| **CUST_K4S2** | 73.84 | 77.64 | 80.73 | 82.48 | 45.55 | 49.95 | **52.75** | **53.92** |
| **CUST_K8S2** | **74.60** | **78.39** | **81.98** | **83.89** | 45.11 | 49.19 | 51.73 | 52.90 |
| **CUST_K8S4** | 72.99 | 77.04 | 80.50 | 82.12 | 44.29 | 48.62 | 51.02 | 52.27 |

*\*Extended sinusoidal table (`EXTEND_POSEMB = True`); standard fixed-length `PosEmb` cannot execute natively beyond $L=64$.*

---

### 4. Zero-Shot Stride Elasticity (`K8S2` $\leftrightarrow$ `K8S4`, Seed 0, $L=256$)

Because parameter shapes depend only on window size $K$ (not stride $S$), checkpoints trained at $S=2$ can be evaluated directly at $S=4$ (and vice versa) with zero fine-tuning:

| Dataset | Native `K8S2` | `K8S2 → K8S4` (Recovery vs. Native `K8S4`) | Native `K8S4` | `K8S4 → K8S2` (Recovery vs. Native `K8S2`) |
| :--- | :---: | :---: | :---: | :---: |
| **Amazon** | 47.86% | 47.42% (99.88%) | 47.48% | 47.83% (99.94%) |
| **News20** | 50.31% | 50.58% (101.48%) | 49.84% | 50.13% (99.65%) |
| **Yahoo** | 67.01% | 66.71% (99.92%) | 66.76% | 66.77% (99.63%) |
| **3-DS Mean** | **55.06%** | **54.90% (100.38%)** | **54.69%** | **54.91% (99.72%)** |

---

### 5. Standard Compression Baselines (Seed 0) & Component Ablation (3-Seed Mean ± SD)

| Variant | IMDB (`K8S4`) | News20 (`K4S2`) | SNLI (`K4S2`) | 3-Dataset Mean |
| :--- | :---: | :---: | :---: | :---: |
| **Cust (Seed 0)** | **86.02%** | **48.80%** | **65.32%** | **66.71%** |
| **AvgPool1d (Seed 0)** | 80.61% (−5.41) | 33.25% (−15.55) | 60.49% (−4.82) | 58.12% (−8.59) |
| **Conv1d (Seed 0)** | 78.07% (−7.94) | 25.57% (−23.23) | 59.01% (−6.31) | 54.22% (−12.50) |
| **Full Cust (3-Seed)** | **85.87 ± 0.33%** | **49.94 ± 0.99%** | 65.54 ± 0.58% | **67.12%** |
| **w/o `pos_weights` (`Cust_PW`)** | 84.55 ± 1.39% (−1.32) | 47.39 ± 2.00% (−2.55) | 65.10 ± 0.24% (−0.44) | 65.68% (−1.43) |
| **w/o `win_out` (`Cust_WO`)** | 82.34 ± 0.17% (−3.53) | 38.61 ± 0.26% (−11.33) | **66.89 ± 0.65%** (+1.35) | 62.61% (−4.50) |

---

## Datasets Used

Preprocessed train/valid/test CSVs are hosted in **GitHub Releases** (`v1.0-data`) to keep the Git history lightweight:

| Dataset | CSV Filename | Task | Classes | `MAXLEN` | `BATCH_SIZE` | `CREATE_ENTAIL` | `TRAIN` | `VALID` | `TEST` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon Reviews** | `data/amazon_reviews_data.csv` | Sentiment (5-star) | 5 | 256 | 64 | `False` | 48K | 12K | 20K |
| **IMDB** | `data/imdb_data.csv` | Binary Sentiment | 2 | 512 | 32 | `False` | 20K | 5K | 25K |
| **20 Newsgroups** | `data/news20_data.csv` | Topic Classification | 20 | 256 | 16 | `False` | 8.8K | 2.2K | 7.3K |
| **SNLI** | `data/snli_data.csv` | Natural Language Inference | 3 | 256 | 64 | `True` | 60K | 5K | 9.8K |
| **Yahoo! Answers** | `data/yahoo_data.csv` | Q&A Topic Classification | 10 | 256 | 64 | `False` | 110K | 27K | 41K |
| **Yelp Reviews** | `data/yelp_reviews_data.csv` | Sentiment (5-star) | 5 | 512 | 64 | `False` | 32K | 8K | 50K |

Download and extract into `datasets/`:

```bash
curl -L https://github.com/bibekjit/sequence_compression_encoder/releases/download/v1.0_data/datasets.zip -o datasets.zip
unzip datasets.zip && rm datasets.zip
```

---

## Model & Training Configuration

| Component | Setting |
| :--- | :--- |
| **Encoder Architecture** | 6 Transformer encoder layers, `D_MODEL = 256`, `N_HEADS = 4`, `FF_UNITS = 1024`, GELU, dropout `0.1` |
| **Embeddings** | Factorized token embedding (`d_model // 2 -> d_model`) + 2-segment embedding (`FactorizeEmbeddingLayer`) |
| **Optimizer** | AdamW (`weight_decay = 0.01`, gradient clipping `1.0`) |
| **LR Schedule** | Linear warmup (`5%` of steps from `1e-8` to `1e-4`) + cosine decay to `1e-8` (`CosineLRScheduler`) |
| **Training Regime** | From scratch, FP32, `EPOCHS = 10`, early stopping patience `2` on validation loss, seeds `{0, 42, 101}` |
| **Loss & Pooling** | Masked mean pooling (`MaskedAvgPool`); `BCEWithLogitsLoss` (binary) / `CrossEntropyLoss` (multiclass) |

---

## Custom Tokenizer & Preprocessing

To keep the from-scratch comparison controlled and identical across all baselines, all experiments use a custom subword tokenizer (`custom_tokenizer.py` + `tokenizer.pkl`, ~28 MB) alongside regex + `spaCy` (`en_core_web_sm`) text normalization in `utils.py`. All the datasets except for SNLI are already preprocessed in the release files, as per the repo. 

* **Special token IDs:** `FactorizeEmbeddingLayer` assumes token ID `0` is `<pad>` (for padding masks) and token ID `2` marks `<sep>` / premise–hypothesis segment boundaries (used for SNLI).
* **Layer independence:** `CustCompression` operates purely on continuous `(B, L, D)` embeddings and boolean `(B, L)` masks and can be paired with any Hugging Face or custom tokenizer.

---

## Compression layer attention plots (local window)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/img1.png" width="100%" />
      <br />
    </td>
    <td align="center" width="50%">
      <img src="results/img2.png" width="100%" />
      <br />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/img4.png" width="100%" />
      <br />
    </td>
    <td align="center" width="50%">
      <img src="results/img3.png" width="100%" />
      <br />
    </td>
  </tr>
</table>

---

## Repository Structure & Reproduction

```text
sequence_compression_encoder/
├── base_layers.py        # CustCompression, Conv1dCompression, AvgPool1dCompression, MHA, CABLE, embeddings
├── encoder_decoder.py    # Transformer EncoderLayer
├── models.py             # PosEmb, NoPE, ALiBi, CABLE, RoPE, Compression, Conv1D, Avg1D encoders
├── custom_tokenizer.py   # Custom BPE tokenizer implementation
├── tokenizer.pkl         # Pretrained BPE tokenizer (~28 MB)
├── utils.py              # Training loop, CosineLRScheduler, spaCy preprocessing, profiling, metrics
├── train.py              # Main 6-dataset, 3-seed benchmark runner
├── ablation.py           # Component (Cust_PW, Cust_WO) and compression baseline (Avg, Conv) ablations
├── extrapolation.py      # Zero-shot 8x length extrapolation runner (L=64 -> 512)
├── stride_ablation.py    # Zero-shot cross-stride evaluation (K8S2 <-> K8S4)
├── results/              # Pre-computed JSON metrics and GPU efficiency logs (38 files)
├── requirements.txt      # Python dependencies
└── README.md
```

### Setup

```bash
git clone https://github.com/bibekjit/sequence_compression_encoder.git
cd sequence_compression_encoder
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Running Experiments

Configure `DATA_FILE`, `MAXLEN`, `BATCH_SIZE`, and `CREATE_ENTAIL` at the top of each script, then run:

```bash
python train.py            # Main 3-seed benchmarks across all 8 encoders
python ablation.py         # Component & AvgPool1d/Conv1d ablations
python extrapolation.py    # Zero-shot 8x length extrapolation
python stride_ablation.py  # Zero-shot K8S2 <-> K8S4 stride transfer
```

---

## Citation

If you use `CustCompression` or this repository in your work, please cite:

```bibtex
@misc{custcompression2026,
  title  = {Sequence Compression Encoder: Position-Aware, Stride-Elastic Compression for Transformers},
  author = {Bibekjit},
  year   = {2026},
  url    = {https://github.com/bibekjit/sequence_compression_encoder}
}
```
