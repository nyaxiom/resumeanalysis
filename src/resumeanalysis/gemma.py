"""Lazy Gemma text inference. Only the cover-letter policy can use the adapter."""

import threading
from contextlib import nullcontext
from typing import Protocol


class Generator(Protocol):
    def generate(self, messages: list[dict]) -> str: ...


class Gemma:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.lock = threading.Lock()
        self.adapter = None

    def _load(self, *, trainable=False):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForMultimodalLM, AutoTokenizer

        s = self.settings
        options = dict(revision=s.gemma_revision, trust_remote_code=False)
        kw = {}
        if s.gemma_quantization == "4bit":
            from transformers import BitsAndBytesConfig

            kw["device_map"] = {"": s.gemma_device}
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=getattr(torch, s.gemma_dtype),
            )
        tokenizer = AutoTokenizer.from_pretrained(s.gemma_model, **options)
        model = (
            AutoModelForMultimodalLM.from_pretrained(
                s.gemma_model,
                **options,
                **kw,
                use_safetensors=True,
                dtype=getattr(torch, s.gemma_dtype),
            )
            .eval()
            .requires_grad_(False)
        )
        if not kw:
            model.to(s.gemma_device)
        if trainable and s.gemma_quantization != "none":
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if s.adapter_revision:
            from peft import PeftModel

            from .registry import download, latest

            commit = (
                latest(s.adapter_repo) if s.adapter_revision == "approved" else s.adapter_revision
            )
            path = download(s.adapter_repo, commit, s.gemma_model, s.gemma_revision)
            model = PeftModel.from_pretrained(model, path, is_trainable=trainable).eval()
            self.adapter = commit
        self.tokenizer, self.model = tokenizer, model

    def complete(self, messages, *, letter=False):
        import torch
        from transformers import GenerationConfig

        s = self.settings
        with self.lock, torch.inference_mode():
            self._load()
            tokens = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            ids = tokens["input_ids"]
            if ids.size(1) + s.gemma_max_tokens > s.gemma_context:
                raise ValueError("Prompt exceeds configured generation budget")
            sample = letter and s.gemma_sample
            cfg = GenerationConfig(
                do_sample=sample,
                top_k=0 if sample else 50,
                top_p=1.0,
                temperature=s.gemma_temperature if sample else 1.0,
                eos_token_id=self.model.generation_config.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                max_new_tokens=s.gemma_max_tokens,
            )
            with self.model.disable_adapter() if self.adapter and not letter else nullcontext():
                out = self.model.generate(
                    **tokens,
                    generation_config=cfg,
                    return_dict_in_generate=True,
                    output_scores=sample,
                )
            action = out.sequences[0, ids.size(1) :]
            eos = cfg.eos_token_id
            if not len(action) or action[-1].item() not in (
                eos if isinstance(eos, list) else [eos]
            ):
                raise RuntimeError("Incomplete generation")
            return self.tokenizer.decode(action, skip_special_tokens=True).strip(), dict(
                stochastic=sample,
                context_ids=ids[0].tolist(),
                action_ids=action.tolist(),
                behavior_logp=[
                    float(torch.log_softmax(logits[0].float(), 0)[token])
                    for logits, token in zip(out.scores or (), action)
                ],
                sampling=cfg.to_diff_dict(),
                temperature=cfg.temperature,
                adapter=self.adapter,
                base=s.gemma_model,
                revision=s.gemma_revision,
                dtype=s.gemma_dtype,
                quantization=s.gemma_quantization,
            )

    def generate(self, messages):
        return self.complete(messages, letter=True)[0]
