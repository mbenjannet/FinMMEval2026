"""
Loads gpt-oss-20b (MXFP4 quantized) and runs single-sample inference.
Intended to be instantiated once at app startup and reused.
"""
from __future__ import annotations

import logging
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

_VALID_ACTIONS = {"BUY", "SELL"}


def _patch_torch_accelerator() -> None:
    """Shim for PyTorch < 2.6: lets the MXFP4 quantizer call
    torch.accelerator.current_accelerator() without crashing."""
    if hasattr(torch, "accelerator"):
        return

    class _Accelerator:
        @staticmethod
        def current_accelerator():
            if torch.cuda.is_available():
                return torch.device("cuda")
            return None

    torch.accelerator = _Accelerator()


class Predictor:
    def __init__(self, model_path: str, max_new_tokens: int = 1024) -> None:
        _patch_torch_accelerator()
        logger.info("Loading tokenizer from %s", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        logger.info("Loading model …")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        logger.info("Model ready on %s", next(self.model.parameters()).device)

    def predict(self, user_content: str) -> dict:
        """
        Run inference on *user_content* and return
        {"recommended_action": "BUY"|"SELL"}.
        Returns {"recommended_action": None, "raw": ...} if nothing parseable.
        """
        messages = [{"role": "user", "content": user_content}]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs.input_ids.shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.15,  # prevents infinite reasoning loops
            )

        generated = output_ids[0][input_len:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        # Fix byte-level BPE artifacts
        raw = raw.replace("\u0120", " ").replace("\u010a", "\n")

        action = self._parse_action(raw)
        if action:
            return {"recommended_action": action}
        logger.warning("Could not parse action from output: %s", raw[:120])
        return {"recommended_action": None, "raw": raw[:200]}

    @staticmethod
    def _parse_action(raw: str) -> str | None:
        match = re.search(
            r'\{[^{}]*"recommended_action"\s*:\s*"(BUY|SELL)"[^{}]*\}',
            raw,
            re.IGNORECASE,
        )
        if match:
            return match.group(1).upper()
        matches = re.findall(r"\b(BUY|SELL)\b", raw, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
        return None
