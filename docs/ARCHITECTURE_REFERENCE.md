# BLIP Architecture Reference

> **Note:** This repository is DEPRECATED and no longer supported. This document is provided for historical and educational reference only.

## Overview

BLIP (Bootstrapping Language-Image Pre-training) is a vision-language model that unifies understanding and generation tasks through a multimodal mixture of encoder-decoder (MED) architecture. The framework leverages a Vision Transformer (ViT) for image encoding and a BERT-based encoder-decoder for text processing, with cross-attention layers enabling multimodal fusion.

**Paper:** [BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation](https://arxiv.org/abs/2201.12086)

**License:** BSD-3-Clause (Copyright 2022, Salesforce.com, Inc.)

---

## Core Components

### 1. Vision Transformer (ViT)

The visual encoder is based on the Vision Transformer architecture from the `timm` library (v0.4.12). Two sizes are supported:

| Variant | Embedding Dimension | Notes |
|---------|-------------------|-------|
| `base`  | 768               | Default for most tasks |
| `large` | 1024              | Higher capacity, used for retrieval and captioning |

The ViT processes input images resized to a configurable `image_size` (224 for pre-training, 384 for most downstream tasks, 480 for VQA and NLVR2). Position embeddings are interpolated when the input resolution differs from the pre-training resolution via `interpolate_pos_embed()`.

### 2. Mixture of Encoder-Decoder (MED)

The text component is a BERT-based model defined in `models/med.py`. It serves three roles:

- **Unimodal text encoder:** Processes text independently (mode=`'text'`).
- **Multimodal encoder:** Fuses image and text features via cross-attention (mode=`'multimodal'`).
- **Language model (decoder):** Generates text conditioned on image features using `BertLMHeadModel`.

**MED Configuration** (`configs/med_config.json`):

| Parameter | Value |
|-----------|-------|
| `hidden_size` | 768 |
| `num_attention_heads` | 12 |
| `num_hidden_layers` | 12 |
| `intermediate_size` | 3072 |
| `hidden_act` | gelu |
| `hidden_dropout_prob` | 0.1 |
| `attention_probs_dropout_prob` | 0.1 |
| `max_position_embeddings` | 512 |
| `vocab_size` | 30524 |
| `encoder_width` | 768 |
| `add_cross_attention` | true |
| `layer_norm_eps` | 1e-12 |
| `pad_token_id` | 0 |
| `type_vocab_size` | 2 |

**BERT Configuration** (`configs/bert_config.json`):

Identical to MED except `vocab_size` is 30522 (2 fewer tokens; MED adds `bos_token_id` and `enc_token_id`).

### 3. Tokenizer

A BERT tokenizer from the `transformers` library (v4.15.0) is used via `init_tokenizer()`. Special tokens include:
- `bos_token_id`: Beginning of sequence (used for decoder generation)
- `enc_token_id`: Encoder token (replaces `[CLS]` for encoder inputs)
- `sep_token_id`: Separator / end of sequence
- `pad_token_id`: Padding token (id=0)

---

## Model Classes

### BLIP_Base (`models/blip.py`)

The foundational multimodal model supporting three forward modes:

```python
class BLIP_Base(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=224, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0)
```

| Mode | Input | Output |
|------|-------|--------|
| `'image'` | image tensor | Image embeddings from ViT |
| `'text'` | text captions | Text hidden states from BERT encoder |
| `'multimodal'` | image + text | Fused multimodal hidden states via cross-attention |

### BLIP_Decoder (`models/blip.py`)

Image captioning model with autoregressive text generation:

```python
class BLIP_Decoder(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=384, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0,
                 prompt='a picture of ')
```

**Generation parameters:** `num_beams=3`, `max_length=30`, `min_length=10`, `top_p=0.9`, `repetition_penalty=1.0`. The prompt prefix (`'a picture of '`) is prepended during generation and masked from the training loss.

### BLIP_VQA (`models/blip_vqa.py`)

Visual Question Answering model with both generative and ranking-based inference:

```python
class BLIP_VQA(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=480, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0)
```

- **Training:** Computes weighted answer loss over question-conditioned decoder outputs.
- **Inference (generate):** Beam search with `num_beams=3`, `max_length=10`, `min_length=1`.
- **Inference (rank):** Reranks candidate answers by log-likelihood using `rank_answer()`.

### BLIP_Retrieval (`models/blip_retrieval.py`)

Image-text retrieval with momentum distillation and negative queues:

```python
class BLIP_Retrieval(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=384, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0,
                 embed_dim=256, queue_size=57600,
                 momentum=0.995, negative_all_rank=False)
```

Key mechanisms:
- **Contrastive learning:** Image-to-text and text-to-image similarity via projected embeddings (`embed_dim=256`).
- **Momentum encoders:** Exponential moving average (momentum=0.995) of visual and text encoders.
- **Negative queues:** FIFO queues of size 57600 storing past embeddings for additional negatives.
- **Temperature:** Learnable parameter initialized at 0.07, clamped to [0.001, 0.5].
- **ITM head:** Binary classifier (`hidden_size -> 2`) for hard negative mining.

### BLIP_ITM (`models/blip_itm.py`)

Image-text matching model for scoring image-text pairs:

```python
class BLIP_ITM(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=384, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0,
                 embed_dim=256)
```

Supports two matching heads:
- `'itm'`: Cross-attention fusion followed by binary classification.
- `'itc'`: Dual-encoder contrastive similarity via projected CLS embeddings.

### BLIP_NLVR (`models/blip_nlvr.py`)

Natural Language Visual Reasoning over image pairs:

```python
class BLIP_NLVR(nn.Module):
    def __init__(self, med_config='configs/med_config.json',
                 image_size=480, vit='base',
                 vit_grad_ckpt=False, vit_ckpt_layer=0)
```

Uses a custom `BertModel` from `models/nlvr_encoder.py` that accepts two image embeddings via dual cross-attention layers (`self0`/`self1`, `dense0`/`dense1`). Classification head: `Linear -> ReLU -> Linear(hidden_size, 2)`.

### BLIP_Pretrain (`models/blip_pretrain.py`)

Pre-training model combining three objectives:
1. **Image-Text Contrastive Learning (ITC)**
2. **Image-Text Matching (ITM)**
3. **Language Modeling (LM)** with caption filtering (CapFilt)

---

## Configuration Summary by Task

### Pre-training (`configs/pretrain.yaml`)

| Parameter
