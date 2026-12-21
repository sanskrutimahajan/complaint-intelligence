"""Fine-tuned encoder router (DistilBERT): the shared routing interface over a model trained in Colab.

Training happens in ``finetune/train_encoder.py`` (on a free GPU; see notebooks/train_encoder.ipynb).
This class loads the saved model and predicts locally (Apple GPU via MPS if available, else CPU).
Needs the optional dependencies: ``pip install -e ".[finetune]"``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from complaint_intel.config import PATHS

ENCODER_DIR = PATHS.artifacts_dir / "encoder"


def _device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        try:  # MPS can be present but unusable (e.g. a PyTorch build newer than the macOS Metal version)
            (torch.ones(2, device="mps").ne(0)).sum().item()
            return torch.device("mps")
        except RuntimeError:
            pass
    return torch.device("cpu")


class EncoderRouter:
    name = "encoder_distilbert"

    def __init__(self, model_dir: Path = ENCODER_DIR, max_length: int = 256, batch_size: int = 64):
        self.model_dir, self.max_length, self.batch_size = Path(model_dir), max_length, batch_size
        self.classes_: list[str] = []
        self.model = self.tokenizer = None
        self.params: dict = {}

    @classmethod
    def load(cls, model_dir: Path = ENCODER_DIR, **kw) -> "EncoderRouter":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        r = cls(model_dir, **kw)
        if not (r.model_dir / "config.json").exists():
            raise FileNotFoundError(f"No trained encoder in {r.model_dir}. Train it in Colab "
                                    "(notebooks/train_encoder.ipynb) and unzip the result there.")
        r.tokenizer = AutoTokenizer.from_pretrained(r.model_dir)
        r.model = AutoModelForSequenceClassification.from_pretrained(r.model_dir).to(_device()).eval()
        id2label = r.model.config.id2label
        r.classes_ = [id2label[i] for i in range(len(id2label))]
        report = r.model_dir / "train_report.json"
        r.params = json.loads(report.read_text()) if report.exists() else {}
        return r

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "EncoderRouter":
        """Training runs on a GPU via finetune/train_encoder.py; locally, load the result instead."""
        raise NotImplementedError("Train with notebooks/train_encoder.ipynb, then EncoderRouter.load().")

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("call EncoderRouter.load() first")
        device = next(self.model.parameters()).device
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(list(texts[i:i + self.batch_size]), truncation=True, max_length=self.max_length,
                                       padding=True, return_tensors="pt").to(device)
                out.append(torch.softmax(self.model(**batch).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)))
