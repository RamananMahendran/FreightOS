"""Local Ollama LLM & Embedding client (`phi3:latest` + `nomic-embed-text:latest`) with graceful offline fallback."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
import httpx

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_MODEL", "phi3:latest")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")


class OllamaClient:
    """Async + sync wrapper over Ollama's REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_CHAT_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model

    def status(self) -> Dict[str, Any]:
        """Quick check of whether Ollama is reachable and which models are available."""
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                models = [m.get("name") for m in r.json().get("models", [])]
                return {
                    "available": True,
                    "base_url": self.base_url,
                    "models": models,
                    "active_model": self.model if self.model in models else (models[0] if models else self.model),
                    "embed_model_available": self.embed_model in models,
                }
        except Exception as exc:
            return {
                "available": False,
                "base_url": self.base_url,
                "models": [],
                "active_model": self.model,
                "embed_model_available": False,
                "error": str(exc),
            }

    async def generate(
        self,
        prompt: str,
        system: str = "",
        format_json: bool = False,
        timeout: float = 45.0,
    ) -> Optional[str]:
        """Calls `/api/generate` asynchronously; returns response text or None if unreachable."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "keep_alive": "15m",
            "options": {"temperature": 0.1, "num_predict": 320},
        }
        if format_json:
            payload["format"] = "json"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{self.base_url}/api/generate", json=payload)
                r.raise_for_status()
                return (r.json().get("response") or "").strip()
        except Exception:
            return None

    async def generate_json(
        self,
        prompt: str,
        system: str = "",
        timeout: float = 20.0,
    ) -> Optional[Dict[str, Any]]:
        """Generates and parses a JSON object from the local Ollama model."""
        raw = await self.generate(prompt=prompt, system=system, format_json=True, timeout=timeout)
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            # Handle occasional markdown fence even in json mode
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(raw[start : end + 1])
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
            return None

    def embed_sync(self, texts: List[str], timeout: float = 10.0) -> Optional[List[List[float]]]:
        """Batch-embeds texts with `nomic-embed-text:latest`; returns None if offline."""
        if not texts:
            return []
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.embed_model, "input": texts},
                )
                r.raise_for_status()
                embs = r.json().get("embeddings")
                if isinstance(embs, list) and len(embs) == len(texts):
                    return embs
                return None
        except Exception:
            return None
