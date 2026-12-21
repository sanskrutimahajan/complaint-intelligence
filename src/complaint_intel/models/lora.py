"""LoRA small-LLM router: Qwen2.5-1.5B plus the adapters trained in Colab, behind the shared interface.

Training happens in ``finetune/train_lora.py`` (4-bit QLoRA on a free GPU; notebooks/train_lora.ipynb).
Locally the base model is loaded in full precision on the CPU (4-bit needs CUDA), the adapters are
merged in, and predictions follow the same interface as every other router.
Needs the optional dependencies: ``pip install -e ".[finetune]"``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from complaint_intel.config import PATHS
from complaint_intel.models.encoder import _device

LORA_DIR = PATHS.artifacts_dir / "lora"


class LoraRouter:
    name = "lora_qwen2.5_1.5b"

    def __init__(self, adapter_dir: Path = LORA_DIR, max_length: int = 256, batch_size: int = 16):
        self.adapter_dir, self.max_length, self.batch_size = Path(adapter_dir), max_length, batch_size
        self.classes_: list[str] = []
        self.model = self.tokenizer = None
        self.params: dict = {}

    @classmethod
    def load(cls, adapter_dir: Path = LORA_DIR, **kw) -> "LoraRouter":
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        r = cls(adapter_dir, **kw)
        if not (r.adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"No LoRA adapter in {r.adapter_dir}. Train it in Colab "
                                    "(notebooks/train_lora.ipynb) and unzip the result there.")
        r.classes_ = json.loads((r.adapter_dir / "labels.json").read_text())
        base_name = PeftConfig.from_pretrained(r.adapter_dir).base_model_name_or_path
        r.tokenizer = AutoTokenizer.from_pretrained(r.adapter_dir)
        base = AutoModelForSequenceClassification.from_pretrained(
            base_name, num_labels=len(r.classes_), torch_dtype=torch.float32)
        base.config.pad_token_id = r.tokenizer.pad_token_id
        r.model = PeftModel.from_pretrained(base, r.adapter_dir).merge_and_unload().to(_device()).eval()
        report = r.adapter_dir / "train_report.json"
        r.params = json.loads(report.read_text()) if report.exists() else {}
        return r

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "LoraRouter":
        """Training runs on a GPU via finetune/train_lora.py; locally, load the result instead."""
        raise NotImplementedError("Train with notebooks/train_lora.ipynb, then LoraRouter.load().")

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("call LoraRouter.load() first")
        device = next(self.model.parameters()).device
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(list(texts[i:i + self.batch_size]), truncation=True, max_length=self.max_length,
                                       padding=True, return_tensors="pt").to(device)
                out.append(torch.softmax(self.model(**batch).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)))
