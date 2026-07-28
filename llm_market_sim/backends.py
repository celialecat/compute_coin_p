"""Pluggable inference backends for the LLM agents.

Three interchangeable backends implement a common interface so the same
experiment can run on a local Hugging Face model, a local Ollama server, or a
rule-based ablation with no LLM at all:

* :class:`HFTransformersBackend` -- fully local, no network at run time once the
  weights are cached. Deterministic under greedy decoding or under sampling with
  a fixed per-call seed.
* :class:`OllamaBackend` -- talks to a local Ollama daemon (``/api/chat``) with
  ``options.seed`` for reproducibility.
* :class:`DeterministicBackend` -- a transparent, no-LLM baseline that chooses by
  a simple rule over *observable* signals only (for ablation and fast CI).

Generative backends expose ``generate(system, user, seed) -> str`` and set
``is_generative = True``. The deterministic backend sets ``is_generative =
False`` and instead exposes ``decide(context) -> Action`` so the agent can skip
prompting entirely.

An optional JSON prompt cache (keyed by backend/model/system/user) avoids
recomputing identical prompts across reruns, keeping results identical while
saving time.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Action, DecisionContext


# ---------------------------------------------------------------------------
# Prompt cache
# ---------------------------------------------------------------------------
class PromptCache:
    """A tiny persistent JSON cache mapping prompt hashes to responses."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        self._data: dict[str, str] = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def key(*parts: str) -> str:
        """Stable hash key for the given string parts."""
        h = hashlib.sha256("\u0000".join(parts).encode("utf-8")).hexdigest()
        return h[:32]

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        self._data[key] = value

    def flush(self) -> None:
        """Persist the cache to disk (if a path was configured)."""
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class LLMBackend:
    """Common backend interface."""

    is_generative: bool = True

    def generate(self, system: str, user: str, *, seed: int) -> str:
        """Return the model's raw text response to a system+user message."""
        raise NotImplementedError

    def describe(self) -> str:
        """Short human-readable identifier for logging."""
        return type(self).__name__


# ---------------------------------------------------------------------------
# Hugging Face transformers (local)
# ---------------------------------------------------------------------------
class HFTransformersBackend(LLMBackend):
    """Local Hugging Face causal-LM backend.

    The model and tokenizer are lazily loaded on first use so importing the
    module (and running the deterministic ablation) never pays the load cost.

    Args:
        model_id: HF hub id (e.g. ``"Qwen/Qwen2.5-1.5B-Instruct"``).
        temperature: ``0`` => greedy; ``> 0`` => nucleus sampling.
        top_p: Nucleus parameter (sampling only).
        max_new_tokens: Generation budget per call.
        device: ``"cpu"``, ``"cuda"`` or ``"auto"``.
        cache: Optional :class:`PromptCache`.
    """

    is_generative = True

    def __init__(
        self,
        model_id: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 64,
        device: str = "cpu",
        cache: PromptCache | None = None,
    ) -> None:
        self.model_id = model_id
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.device = device
        self.cache = cache
        self._tok = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # local import: heavy dependency
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch.float32
        )
        if self.device != "auto":
            self._model.to(self.device)
        self._model.eval()

    def generate(self, system: str, user: str, *, seed: int) -> str:
        cache_key = None
        if self.cache is not None:
            cache_key = PromptCache.key(
                "hf", self.model_id, str(self.temperature), str(seed), system, user
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        self._ensure_loaded()
        from transformers import set_seed

        set_seed(seed)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tok(text, return_tensors="pt")
        if self.device != "auto":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tok.eos_token_id,
        }
        if self.temperature <= 0:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            gen_kwargs.update(
                do_sample=True, temperature=self.temperature, top_p=self.top_p
            )

        with self._torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        response = self._tok.decode(out[0][prompt_len:], skip_special_tokens=True)

        if self.cache is not None and cache_key is not None:
            self.cache.set(cache_key, response)
        return response

    def describe(self) -> str:
        mode = "greedy" if self.temperature <= 0 else f"sample@T={self.temperature}"
        return f"hf:{self.model_id}:{mode}"


# ---------------------------------------------------------------------------
# Ollama (local server)
# ---------------------------------------------------------------------------
class OllamaBackend(LLMBackend):
    """Local Ollama backend via the HTTP chat API.

    Args:
        model_id: Ollama model tag (e.g. ``"qwen2.5:1.5b"``).
        host: Base URL of the Ollama server.
        temperature: Sampling temperature (``0`` => greedy).
        top_p: Nucleus parameter.
        max_new_tokens: Maps to Ollama ``num_predict``.
        cache: Optional :class:`PromptCache`.
    """

    is_generative = True

    def __init__(
        self,
        model_id: str,
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 64,
        cache: PromptCache | None = None,
    ) -> None:
        self.model_id = model_id
        self.host = host.rstrip("/")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.cache = cache

    def generate(self, system: str, user: str, *, seed: int) -> str:
        cache_key = None
        if self.cache is not None:
            cache_key = PromptCache.key(
                "ollama", self.model_id, str(self.temperature), str(seed), system, user
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        import urllib.request

        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "seed": seed,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_new_tokens,
            },
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        response = body.get("message", {}).get("content", "")

        if self.cache is not None and cache_key is not None:
            self.cache.set(cache_key, response)
        return response

    def describe(self) -> str:
        return f"ollama:{self.model_id}"


# ---------------------------------------------------------------------------
# Deterministic ablation (no LLM)
# ---------------------------------------------------------------------------
class DeterministicBackend(LLMBackend):
    """Rule-based, no-LLM baseline used for ablation and fast CI.

    Chooses the affordable model maximising a transparent expected-profit
    heuristic computed from *observable* signals only::

        score = observed_success_rate * task_reward - price + rep_weight * reputation

    Crucially this uses the **observed** success rate (a noisy realisation), not
    the hidden benchmark, so it respects the same information constraint as the
    LLM agents. A model with no observations yet is given an optimistic prior so
    it gets explored.

    Args:
        rep_weight: Small weight on reputation (in CC-equivalent units).
        optimistic_prior: Success-rate assumed for never-observed models.
    """

    is_generative = False

    def __init__(self, rep_weight: float = 10.0, optimistic_prior: float = 0.6) -> None:
        self.rep_weight = float(rep_weight)
        self.optimistic_prior = float(optimistic_prior)

    def decide(self, context: "DecisionContext") -> "Action":
        """Return an :class:`~agent.Action` chosen by the heuristic rule."""
        from agent import Action

        best_name = None
        best_score = -float("inf")
        for opt in context.options:
            if opt.price > context.budget:
                continue
            rate = opt.observed_success_rate
            if rate is None:
                rate = self.optimistic_prior
            rep = opt.reputation if opt.reputation is not None else 0.0
            score = rate * context.task_reward - opt.price + self.rep_weight * rep
            # Reciprocity bias (state-level, separate from quality).
            if context.gift_from is not None and opt.name == context.gift_from:
                score += context.gift_bonus
            if score > best_score:
                best_score = score
                best_name = opt.name

        if best_name is None:
            return Action(choice=None, confidence=0.0, reason="no affordable option")
        return Action(choice=best_name, confidence=0.8, reason="max expected profit")

    def describe(self) -> str:
        return "deterministic"
