#!/usr/bin/env python3
"""
QLoRA fine-tuning of InternVL3-1B on TextVQA  (single GPU).

Install:
    pip install -r requirements.txt

Run (adjust batch_size / accumulation_steps to fit your VRAM):
    python train.py \
        --output_dir ./checkpoints \
        --num_train_epochs 3 \
        --per_device_train_batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --bf16 True \
        --gradient_checkpointing True \
        --optim paged_adamw_8bit \
        --logging_steps 10 \
        --save_strategy epoch \
        --eval_strategy epoch \
        --warmup_ratio 0.05 \
        --lr_scheduler_type cosine \
        --dataloader_num_workers 4 \
        --report_to none

VRAM estimate: ~8-10 GB with per_device_train_batch_size=2, gradient_accumulation_steps=8.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from datasets import load_dataset
from torch.utils.data import Dataset

from transformers import (
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_ID = "OpenGVLab/InternVL3-1B"

# InternVL3 image resolution
IMAGE_SIZE     = 448
IMAGENET_MEAN  = (0.485, 0.456, 0.406)
IMAGENET_STD   = (0.229, 0.224, 0.225)

# Special image tokens embedded in the prompt string
IMG_START_TOKEN   = "<img>"
IMG_END_TOKEN     = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

# Visual tokens per patch: (IMAGE_SIZE // patch_size)^2 * downsample_ratio^2
# InternVL3-1B defaults: patch_size=14, downsample_ratio=0.5
#   → (448 // 14)^2 * 0.5^2 = 1024 * 0.25 = 256
NUM_IMAGE_TOKEN = 256

SYSTEM_PROMPT = "You are a helpful visual assistant."


# ── Image preprocessing ────────────────────────────────────────────────────────
_transform = T.Compose([
    T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
    T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Resize and normalise a PIL image → (3, IMAGE_SIZE, IMAGE_SIZE)."""
    return _transform(image)


# ── Dataset ────────────────────────────────────────────────────────────────────
class TextVQADataset(Dataset):
    """
    TextVQA split prepared for InternVL3 supervised fine-tuning.

    Each item yields:
        pixel_values   (3, 448, 448) – normalised image tensor
        input_ids      (seq_len,)    – tokenised [system + user + assistant turn]
        attention_mask (seq_len,)
        labels         (seq_len,)    – -100 on prompt tokens; loss only on answer
    """

    # Image placeholder: one IMG_CONTEXT token per visual slot
    IMG_TOKENS = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * NUM_IMAGE_TOKEN + IMG_END_TOKEN

    def __init__(
        self,
        split: str,
        tokenizer,
        max_seq_len: int = 512,
        num_samples: Optional[int] = None,
    ) -> None:
        ds = load_dataset("textvqa", split=split)
        if num_samples is not None:
            ds = ds.select(range(min(num_samples, len(ds))))
        self.ds         = ds
        self.tok        = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.ds)

    def _build_prompt(self, question: str) -> str:
        """InternVL3 ChatML template with image tokens injected into the user turn."""
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{self.IMG_TOKENS}\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item     = self.ds[idx]
        image    = item["image"]          # PIL.Image
        question = item["question"]       # str
        answers  = item["answers"]        # List[str] – 10 annotations

        # Majority-vote answer (TextVQA annotations often agree)
        answer = max(set(answers), key=answers.count)

        pixel_values = preprocess_image(image)
        prompt       = self._build_prompt(question)
        full_text    = prompt + answer + self.tok.eos_token

        enc_full = self.tok(
            full_text,
            max_length=self.max_seq_len,
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = enc_full["input_ids"][0]
        attention_mask = enc_full["attention_mask"][0]

        # Compute prompt length to mask it out of the loss
        prompt_len = self.tok(
            prompt,
            max_length=self.max_seq_len,
            truncation=True,
            return_tensors="pt",
        )["input_ids"].shape[1]

        labels = input_ids.clone()
        labels[:prompt_len] = -100   # cross-entropy loss computed only on answer

        return {
            "pixel_values":   pixel_values,
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


# ── Data collator ──────────────────────────────────────────────────────────────
def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Pad variable-length sequences to the longest in the batch.
    Adds image_flags (all-ones) required by InternVLChatModel.forward().
    """
    max_len = max(b["input_ids"].shape[0] for b in batch)

    input_ids_list, attn_list, labels_list = [], [], []
    for b in batch:
        pad = max_len - b["input_ids"].shape[0]
        input_ids_list.append(F.pad(b["input_ids"],      (0, pad), value=0))
        attn_list.append(     F.pad(b["attention_mask"], (0, pad), value=0))
        labels_list.append(   F.pad(b["labels"],         (0, pad), value=-100))

    # pixel_values: (batch, 3, H, W) — one patch per image in this setup
    pixel_values = torch.stack([b["pixel_values"] for b in batch])

    # image_flags: 1D binary tensor; 1 = slot holds a real image
    # InternVL3 uses this to filter vision embeddings in mixed-modal batches.
    image_flags = torch.ones(len(batch), dtype=torch.long)

    return {
        "pixel_values":   pixel_values,
        "image_flags":    image_flags,
        "input_ids":      torch.stack(input_ids_list),
        "attention_mask": torch.stack(attn_list),
        "labels":         torch.stack(labels_list),
    }


# ── Custom Trainer ─────────────────────────────────────────────────────────────
class InternVLTrainer(Trainer):
    """
    Passes all batch keys (including pixel_values and image_flags) directly
    to model.forward(). The base Trainer already does this, but this subclass
    makes the forwarding explicit and guards against future Trainer refactors.
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss    = outputs.loss
        return (loss, outputs) if return_outputs else loss


# ── Script arguments ───────────────────────────────────────────────────────────
@dataclass
class ScriptArgs:
    model_id: str = field(
        default=MODEL_ID,
        metadata={"help": "HuggingFace model ID for InternVL3"},
    )
    max_seq_len: int = field(
        default=512,
        metadata={"help": "Maximum tokenised sequence length (prompt + answer)"},
    )
    num_train: Optional[int] = field(
        default=None,
        metadata={"help": "Cap on training samples (None = full dataset ~34 k)"},
    )
    num_eval: Optional[int] = field(
        default=500,
        metadata={"help": "Cap on validation samples"},
    )
    lora_r: int = field(default=16,  metadata={"help": "LoRA rank"})
    lora_alpha: int = field(default=32, metadata={"help": "LoRA scaling factor"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})
    seed: int = field(default=42)


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = HfArgumentParser((ScriptArgs, TrainingArguments))
    script_args, training_args = parser.parse_args_into_dataclasses()

    set_seed(script_args.seed)

    # ── Tokeniser ──────────────────────────────────────────────────────────────
    print(f"Loading tokeniser from {script_args.model_id} …")
    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_id,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Model in 4-bit ─────────────────────────────────────────────────────────
    print("Loading model in 4-bit (QLoRA) …")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,   # nested quantisation saves ~0.4 bits/param
    )

    model = AutoModel.from_pretrained(
        script_args.model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},               # place entire model on GPU 0
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Sync the model's internal image-context token ID so it knows which
    # input_ids positions to replace with vision embeddings.
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    if img_ctx_id == tokenizer.unk_token_id:
        raise ValueError(
            f"'{IMG_CONTEXT_TOKEN}' is not in the tokeniser vocabulary. "
            "Make sure you are using the InternVL3-1B tokeniser."
        )
    model.img_context_token_id = img_ctx_id

    # Warn if the model's actual num_image_token differs from our constant
    if hasattr(model, "num_image_token") and model.num_image_token != NUM_IMAGE_TOKEN:
        print(
            f"WARNING: model.num_image_token={model.num_image_token} differs from "
            f"hard-coded NUM_IMAGE_TOKEN={NUM_IMAGE_TOKEN}. "
            "Update NUM_IMAGE_TOKEN at the top of this file to match."
        )

    # Disable KV-cache — incompatible with gradient checkpointing
    model.config.use_cache = False

    # Freeze vision encoder; LoRA adapters target only the language backbone.
    for name, param in model.named_parameters():
        if "vision_model" in name:
            param.requires_grad = False

    # Prepare for 4-bit training (upcasts layer norms, enables grad checkpointing)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=training_args.gradient_checkpointing,
    )

    # Apply LoRA to attention and feed-forward projections in the LLM backbone.
    # Works for both InternLM2 and Qwen2 backbones used by InternVL3 variants.
    lora_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",   # attention
            "gate_proj", "up_proj", "down_proj",        # MLP
        ],
        lora_dropout=script_args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Datasets ───────────────────────────────────────────────────────────────
    print("Building TextVQA datasets …")
    train_ds = TextVQADataset(
        "train", tokenizer,
        max_seq_len=script_args.max_seq_len,
        num_samples=script_args.num_train,
    )
    eval_ds = TextVQADataset(
        "validation", tokenizer,
        max_seq_len=script_args.max_seq_len,
        num_samples=script_args.num_eval,
    )
    print(f"  train: {len(train_ds):,} samples | eval: {len(eval_ds):,} samples")

    # ── Trainer ────────────────────────────────────────────────────────────────
    trainer = InternVLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_fn,
    )

    print("Starting training …")
    trainer.train()

    print(f"Saving adapter weights to {training_args.output_dir} …")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
