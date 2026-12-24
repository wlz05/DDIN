# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection

**DDIN** detects multimodal fake news through domain-aware disentanglement and interaction between text and image features. DDIN is accepted by WISE 2026 (Research Paper).

Designed for fake news detection on multiple multimodal datasets including Weibo (9 domains), Weibo21 (9 domains), and FineFake (7 domains).

---

## Architecture

```mermaid
---
config:
  block:
    padding: 26
  themeCSS: |
    path[marker-end] {
      stroke: #687a90 !important;
      stroke-width: 1.4px !important;
    }
    marker[id$="-pointEnd"], marker[id$="-pointEnd-margin"] {
      overflow: visible;
    }
    marker[id$="-pointEnd"] path, marker[id$="-pointEnd-margin"] path {
      fill: none !important;
      stroke: #687a90 !important;
      stroke-width: 1.4px !important;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
    marker[id$="-pointEnd"][refX="5"] path {
      d: path("M 0.8 1.4 L 5 5 L 0.8 8.6");
    }
    marker[id$="-pointEnd"][refX="6"] path {
      d: path("M 2.8 2.2 L 6 5 L 2.8 7.8");
    }
    marker[id$="-pointEnd-margin"] path {
      d: path("M 7.8 3.85 L 11.5 7 L 7.8 10.15");
    }
---
block-beta
    columns 1
    A["<b>1. Encode text and images</b><br/>BERT and MAE local tokens<br/>CLIP text and image embeddings"]
    B["<b>2. Project features at multiple scales</b><br/>Project CLIP embeddings and pooled MAE features<br/>Retain local tokens for cross-attention"]
    C["<b>3. Compare the modalities at three levels</b><br/>Local to local: masked text-to-image attention<br/>Global to local: CLIP text and pooled MAE<br/>Global to global: CLIP image, text, and their difference"]
    D["<b>4. Combine and weight conflicts</b><br/>Hierarchical conflict interaction<br/>Weight the three signals using the news domain"]
    E["<b>5. Fuse features and classify</b><br/>Weighted conflict, projected CLIP text and image,<br/>and their elementwise product feed the classifier"]
    A --> B
    B --> C
    C --> D
    D --> E
```

### Key Contributions

- **Multi-Granularity Inconsistency Mining**: Captures conflict signals between text and images at three granularities — Global-Global, Global-Local, and Local-Local.
- **Hierarchical Conflict Synergy**: A Transformer-based module that enables conflict features at different granularities to communicate and reinforce each other.
- **Domain-Adaptive Weighting**: Dynamically adjusts the importance of different inconsistency signals based on the news domain across up to nine domain categories, depending on the dataset.
- **Multi-Scale Semantic Projection**: Employs multiple parallel projection channels to capture polysemous semantic correspondences between text and images.

## Requirements

<div align="center">

| Dependency | Version |
|:---:|:---:|
| Python | 3.10 (Ubuntu 22.04) |
| PyTorch | 2.1.0 |
| GPU | Single NVIDIA GeForce RTX 4090 |
| CUDA | 12.1 |
| numpy | 1.23.2 |
| transformers | latest |
| cn_clip | latest |
| openai/CLIP | latest (git) |
| timm | latest |
| positional_encodings | latest |
| open_clip_torch | latest |
| scikit-learn | latest |
| pandas | latest |
| openpyxl | latest |
| matplotlib | latest |
| seaborn | latest |
| tqdm | latest |
| ftfy | latest |
| regex | latest |

</div>

### Installation

Clone the repository and install dependencies with the Python interpreter used for training:

```bash
git clone https://github.com/wlz05/DDIN.git
cd DDIN
python -m pip install -r requirements.txt
```

If you already have the checkout, enter its root and run only the installation command. All remaining commands use paths relative to that root.

## Model inputs

Place the Chinese RoBERTa tokenizer and weights in `./pretrained_model/chinese_roberta_wwm_base_ext_pytorch/`. Store the MAE checkpoint at `./model_weights/mae_pretrain_vit_base.pth` and cache the Chinese CLIP weights in `./model_weights/clip_cn/`.

## Quick Start

### Prepare Partitions and Image Caches

Place the released Weibo ID dictionaries under `data/` and the Weibo21 reference pickles under `weibo21/`. Prepare the annotations alongside them, then build and audit the image caches with these commands.

For FineFake, keep the original table in `FineFake/FineFake.pkl`. When it includes a complete `split`, `partition` or `subset` column, run `python -B -m utils.fsplit --root FineFake`. For an unpartitioned table, set `PARTITION_SEED` once and run the following command to reproduce the 6:2:2 classification protocol. This records a reproducible local assignment with each source row. Exact released membership requires row-level assignments.

```bash
python -B -m utils.fsplit --root FineFake --seed "${PARTITION_SEED:?Set PARTITION_SEED}"
```

Prepare caches for the datasets in use. The audit checks their annotations and membership before training.

```bash
python -B -m utils.extract --dataset weibo --root data
python -B -m utils.extract --dataset weibo21 --root weibo21
python -B -m utils.extract --dataset finefake --root FineFake
python -B -m utils.audit
```

### Training

```bash
# Weibo (9 domains)
python main.py --dataset weibo --epoch 50 --batchsize 64 --lr 0.0001 --gpu 0

# Weibo21 (9 domains)
python main.py --dataset weibo21 --epoch 50 --batchsize 64 --lr 0.0001 --gpu 0

# FineFake (7 domains) - DDIN
python main.py --dataset finefake --model_name DDIN --epoch 50 --batchsize 64 --lr 0.0001 --gpu 0

# FineFake (7 domains) - GossipCop PLE-FEND model variant
python main.py --dataset finefake --model_name Gossip --epoch 50 --batchsize 64 --lr 0.0001 --gpu 0
```

### Arguments

<div align="center">

| Argument | Default | Description |
|:---:|:---:|:---:|
| `--model_name` | `DDIN` | `DDIN` or `Gossip` (FineFake only) |
| `--root_path` | dataset default | Relative prepared dataset root |
| `--official_root` | dataset root | Relative directory containing released partition references |
| `--dataset` | `weibo21` | Dataset: `weibo`, `weibo21`, `finefake` |
| `--epoch` | `50` | Number of training epochs |
| `--max_len` | `128` | Maximum text sequence length |
| `--batchsize` | `64` | Batch size |
| `--lr` | `0.0001` | Learning rate |
| `--gpu` | `0` | Single GPU ID exposed as `cuda:0` through `CUDA_VISIBLE_DEVICES` |
| `--emb_type` | `bert` | BERT tokenization |
| `--early_stop` | `5` | Early stopping patience (epochs) |
| `--seeds` | Built-in grid | Independent training runs and equal-weight seed-metric aggregation |
| `--seed` | unset | Set the run seed |
| `--bert_emb_dim` | `768` | BERT embedding dimension |

</div>

The AdamW weight decay is **0.01** in the training configuration. Text preparation uses a maximum of **128 tokens**; CLIP follows its encoder context limit.

---

## Data Workflow

### 1. Data Partitions

<div align="center">

| Dataset | Partition source | Prepared annotations |
| :---: | :---: | :---: |
| Weibo | Released `train_id.pickle`, `validate_id.pickle`, and `test_id.pickle`; retain each post's assigned subset | `data/train_origin.csv`, `val_origin.csv`, `test_origin.csv` |
| Weibo21 | Released `train.pkl`, `val.pkl`, and `test.pkl`; retain the released subset when preparing multimodal Excel annotations | `weibo21/train_datasets.xlsx`, `val_datasets.xlsx`, `test_datasets.xlsx` |
| FineFake | Supplied membership or a fixed **6:2:2** classification reproduction | `FineFake/train.csv`, `val.csv`, `test.csv` |

</div>

Use the released Weibo post IDs to assign partitions and retain `post_id` in the prepared CSVs. For Weibo21, use the three released partitions and filter the undetermined category. Prepare Weibo21 annotations from the corresponding released subset, retaining content and labels while mapping the nine named domains to the English category names below. Put the reference pickles in the dataset root, or select their directory with `--official_root`. Training compares the prepared rows with these references before initializing a backbone.

The FineFake loader checks each export against the original table and its recorded assignment. In Weibo and Weibo21, 0 means real and 1 means fake. FineFake uses the reverse convention. Keep the same assignments throughout training and evaluation.

FineFake preparation retains every input row, including missing or whitespace-only text, and preserves its label, source identifiers and original index during partitioning. Missing text becomes an empty string. The source pickle remains unchanged; the resulting CSVs retain the complete input membership for all training seeds.

Official Weibo IDs and Weibo21 annotation multiplicities must match their complete released partitions. Weibo21 applies the same upstream undetermined-category filter during reference matching, leakage auditing and data loading. Missing text becomes an empty string and retains its sample, label and images in every dataset.

The audit rejects cross-partition text, image and source identities before training. It compares trimmed, Unicode-normalized source IDs and preserves leading zeros in text IDs. Store large identifiers as text to avoid spreadsheet rounding. The audit never reallocates eligible rows.

### 2. Image Caches

Create MAE and CLIP image tensors independently for `train`, `val`, and `test`. Each pickle contains the tensor, the annotation file's SHA-256, and its preprocessing view (`mae` or `clip`). Cache rows follow the annotation file's original order, including Weibo21's undetermined-category rows. The loader applies the category filter through original row indices; empty-text rows remain aligned with both image views. Every row requires a readable source image. Rebuild both views whenever an annotation file changes.

Preprocessing uses fixed image transforms and normalization constants. BERT, MAE, and CLIP encode the inputs inside the model. The caches contain preprocessed images; preprocessing loads no learned statistics from the dataset. Apply Chinese-CLIP preprocessing to the CLIP image inputs.

DDIN uses the binary BERT attention mask for local text pooling and both directions of local-local conflict aggregation. Padded queries contribute no attention evidence or averaging weight. An entirely masked text sequence contributes zero local input statistics; the remaining learned projections and image/global branches retain their normal behavior. Malformed masks fail before backbone inference.

### 3. Training Samples

The training loader draws only from `train`, with shuffling enabled. Validation and test loaders preserve their sample order and include the final partial batch. Valid text rows retain their original label, domain, and image alignment. The DDIN driver applies FGM during optimization and maintains EMA model weights. Training seeds change model initialization and training order while the three annotation files remain fixed.

### 4. Validation and Model Selection

After each epoch, evaluate the held-out `val` loader with gradients disabled. Select the checkpoint with the highest validation macro-F1 and stop after the configured patience. The DDIN driver validates and saves EMA weights; the Gossip driver saves its validation-selected weights. The first valid epoch establishes the initial checkpoint.

### 5. Final Test

Reload the selected checkpoint, set evaluation mode, and process the complete `test` loader once. Report accuracy, macro precision, macro recall, macro-F1, ROC-AUC, and per-domain metrics from these predictions. Repeat the fixed partition workflow for each training run, then aggregate the test metrics.

The launcher saves per-run checkpoints and metric records under `./param_model/`. It aggregates metrics from the selected checkpoints only after all runs complete.

### Dataset Category Mapping

<div align="center">

| Dataset   | Domains | Categories |
|:---:|:---:|:---:|
| **Weibo** | 9 | Economy, Health, Military, Science, Politics, International, Education, Entertainment, Society |
| **Weibo21** | 9 | Technology, Military, Education, Disaster, Politics, Healthcare, Finance, Entertainment, Society |
| **FineFake** | 7 | Politics, Entertainment, Business, Health, Society, Conflict, Uncategorized |

</div>

> **Note:** DDIN dynamically sets `num_domains = len(category_dict)`, adapting to any number of categories.

---

## Training Techniques

<div align="center">

| Technique | Description |
|:---:|:---:|
| **FGM Adversarial Training** | Applies perturbation to BERT embeddings to improve model robustness |
| **EMA (Exponential Moving Average)** | Smooths model parameters for better generalization |
| **Warmup + Cosine Annealing** | Linear warmup for the first 3 epochs, followed by cosine decay |
| **Layer-wise Learning Rate** | BERT layers use 0.1× base learning rate; other layers use full rate |
| **Multi-Task Auxiliary Loss** | Joint training with fusion, image, and text auxiliary classifiers |
| **Domain-Adaptive Contrastive Loss** | Enhances cross-modal consistency learning with domain-aware weighting |
| **Mixture of Experts (MoE)** | Per-domain specific + shared experts with learned gating networks |
| **Early Stopping** | Training halts when validation performance stops improving for N epochs |

</div>

---

## Tests

```bash
python -B -m unittest verify.boundary verify.protocol -v
```

The regression suite covers metrics, official partition references, fixed FineFake ratios, aligned image caches, preprocessing views, validation selection, checkpoint restoration, and the training-to-test sequence.

Custom dataset roots use relative paths through `main.py --root_path`, `utils.fsplit --root`, and `utils.extract --root`.

## License

This project is intended for academic research purposes only. MIT License.
