"""Cliente unificado LLM/VLM: DeepSeek API, Google Gemini, OpenAI-compatible, Ollama local y Offline Certificado."""
from __future__ import annotations

import base64
import os
from typing import Any, Dict, Optional

import requests


class UnifiedLLMClient:
    """Abstrae llamadas LLM/VLM (DeepSeek, Gemini, OpenAI/Groq, Ollama) con respaldo seguro a Offline."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.15,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "offline")).strip().lower()
        self.temperature = temperature

        if self.provider == "deepseek":
            self.api_key = (api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
            self.model = (model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")).strip()
            self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).rstrip("/")
        elif self.provider == "gemini":
            self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
            self.model = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()
            self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        elif self.provider == "openai":
            self.api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
            self.model = (model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()
            self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        elif self.provider == "ollama":
            self.api_key = ""
            self.model = (model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")).strip()
            self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        else:
            self.provider = "offline"
            self.api_key = ""
            self.model = "motor-normativo-determinista-v1"
            self.base_url = ""

    @property
    def is_live_llm(self) -> bool:
        if self.provider in ("deepseek", "gemini", "openai"):
            return bool(self.api_key.strip())
        if self.provider == "ollama":
            return True
        return False

    @property
    def supports_native_vision(self) -> bool:
        return self.provider in ("gemini", "openai", "ollama")

    def test_connection(self, timeout: int = 20) -> Dict[str, Any]:
        """Prueba ligera de conectividad y autenticación contra el proveedor configurado."""
        if not self.is_live_llm:
            return {
                "ok": False,
                "provider": self.provider,
                "message": "No hay API Key configurada (modo offline activo).",
            }
        res = self.generate(
            system_prompt="Eres un verificador de estado técnico. Responde únicamente con: CONEXION_OK",
            user_prompt="Confirma conectividad operativa.",
            timeout=timeout,
        )
        if res["ok"]:
            return {
                "ok": True,
                "provider": res["provider_used"],
                "message": f"Conexión verificada correctamente con {res['provider_used']}.",
            }
        return {
            "ok": False,
            "provider": self.provider,
            "message": f"Error al conectar con {self.provider}: {res.get('error', 'Error desconocido')}",
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: Optional[bytes] = None,
        image_mime: str = "image/jpeg",
        timeout: int = 60,
    ) -> Dict[str, Any]:
        """Devuelve {'ok': bool, 'text': str, 'provider_used': str, 'error': Optional[str]}."""
        if not self.is_live_llm:
            return {"ok": False, "text": "", "provider_used": "offline", "error": "Modo offline activo"}

        try:
            if self.provider == "deepseek":
                return self._call_deepseek(system_prompt, user_prompt, image_bytes, timeout)
            if self.provider == "gemini":
                return self._call_gemini(system_prompt, user_prompt, image_bytes, image_mime, timeout)
            if self.provider == "openai":
                return self._call_openai(system_prompt, user_prompt, image_bytes, image_mime, timeout)
            if self.provider == "ollama":
                return self._call_ollama(system_prompt, user_prompt, image_bytes, timeout)
        except Exception as exc:
            return {"ok": False, "text": "", "provider_used": "offline_fallback", "error": str(exc)}

        return {"ok": False, "text": "", "provider_used": "offline", "error": "Proveedor no configurado"}

    def _call_deepseek(
        self, system_prompt: str, user_prompt: str, image_bytes: Optional[bytes], timeout: int
    ) -> Dict[str, Any]:
        """Cliente nativo para DeepSeek API (compatible con deepseek-chat y deepseek-reasoner)."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        effective_prompt = user_prompt
        if image_bytes:
            effective_prompt += (
                "\n\n[Nota de integración multimodal: La percepción visual y fotométrica fue ejecutada por "
                "YOLO26s-seg + OpenCV; emite el diagnóstico técnico-normativo a partir de las métricas verificadas "
                "y los fragmentos CE.010 / MCV MTC proporcionados.]"
            )

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": effective_prompt},
            ],
            "stream": False,
        }
        if "reasoner" not in self.model.lower():
            payload["temperature"] = self.temperature
            payload["max_tokens"] = 2048
        else:
            payload["max_tokens"] = 4096

        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        message = data["choices"][0]["message"]
        text = (message.get("content") or "").strip()
        return {
            "ok": True,
            "text": text,
            "provider_used": f"deepseek/{self.model}",
            "reasoning": message.get("reasoning_content"),
            "error": None,
        }

    def _call_gemini(
        self, system_prompt: str, user_prompt: str, image_bytes: Optional[bytes], image_mime: str, timeout: int
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        parts: Any = [{"text": user_prompt}]
        if image_bytes:
            parts.append({
                "inline_data": {
                    "mime_type": image_mime,
                    "data": base64.b64encode(image_bytes).decode("utf-8"),
                }
            })
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": self.temperature, "maxOutputTokens": 2048},
        }
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return {"ok": True, "text": text, "provider_used": f"gemini/{self.model}", "error": None}

    def _call_openai(
        self, system_prompt: str, user_prompt: str, image_bytes: Optional[bytes], image_mime: str, timeout: int
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        if image_bytes:
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
            ]
        else:
            user_content = user_prompt
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return {"ok": True, "text": text, "provider_used": f"openai/{self.model}", "error": None}

    def _call_ollama(
        self, system_prompt: str, user_prompt: str, image_bytes: Optional[bytes], timeout: int
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        user_msg: Dict[str, Any] = {"role": "user", "content": user_prompt}
        if image_bytes:
            user_msg["images"] = [base64.b64encode(image_bytes).decode("utf-8")]
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"]
        return {"ok": True, "text": text, "provider_used": f"ollama/{self.model}", "error": None}
