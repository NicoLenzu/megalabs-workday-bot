import json
import logging
from collections.abc import AsyncIterator

import httpx
from google import genai
from google.genai import types

from .config import settings

logger = logging.getLogger(__name__)

_gemini: genai.Client | None = None


def gemini_client() -> genai.Client:
    global _gemini
    if _gemini is None:
        if not settings.gemini_api_key:
            raise RuntimeError(
                "Falta GEMINI_API_KEY. Copiá .env.example a .env y completá la key."
            )
        _gemini = genai.Client(api_key=settings.gemini_api_key)
    return _gemini


async def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    """task_type: RETRIEVAL_DOCUMENT o RETRIEVAL_QUERY."""
    if settings.embedding_provider == "ollama":
        return await _ollama_embed(texts)

    client = gemini_client()
    salida: list[list[float]] = []
    # Lotes chicos para no pegarle al límite por request.
    for i in range(0, len(texts), 20):
        lote = texts[i : i + 20]
        respuesta = await client.aio.models.embed_content(
            model=settings.embed_model,
            contents=lote,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embed_dim,
            ),
        )
        salida.extend([list(e.values) for e in respuesta.embeddings])
    return salida


async def generate_stream(system: str, prompt: str) -> AsyncIterator[str]:
    if settings.llm_provider == "ollama":
        async for token in _ollama_generate(system, prompt):
            yield token
        return

    client = gemini_client()
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.2,
        max_output_tokens=900,
    )
    stream = await client.aio.models.generate_content_stream(
        model=settings.gemini_model,
        contents=prompt,
        config=config,
    )
    async for chunk in stream:
        try:
            texto = chunk.text
        except Exception:
            texto = None
        if texto:
            yield texto


async def _ollama_embed(texts: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(
            f"{settings.ollama_base_url}/api/embed",
            json={"model": settings.ollama_embed_model, "input": texts},
        )
        r.raise_for_status()
        data = r.json()
    return data["embeddings"]


async def _ollama_generate(system: str, prompt: str) -> AsyncIterator[str]:
    payload = {
        "model": settings.ollama_llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "options": {"temperature": 0.2},
    }
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST", f"{settings.ollama_base_url}/api/chat", json=payload
        ) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                texto = data.get("message", {}).get("content", "")
                if texto:
                    yield texto
