import hashlib
import json
import logging
import sqlite3
from pathlib import Path

from . import providers
from .config import settings

logger = logging.getLogger(__name__)


def _db_path() -> Path:
    path = Path(settings.cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def init_cache() -> None:
    with sqlite3.connect(_db_path()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                task TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def _key(text: str, task: str) -> str:
    raw = "|".join(
        [
            settings.embedding_provider,
            settings.embed_model if settings.embedding_provider == "gemini" else settings.ollama_embed_model,
            task,
            str(settings.embed_dim),
            text,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _lookup(keys: list[str]) -> dict[str, list[float]]:
    if not keys:
        return {}
    placeholders = ",".join("?" for _ in keys)
    with sqlite3.connect(_db_path()) as conn:
        rows = conn.execute(
            f"SELECT key, vector FROM embedding_cache WHERE key IN ({placeholders})",
            keys,
        ).fetchall()
    return {k: json.loads(v) for k, v in rows}


def _store(entries: list[tuple[str, list[float]]], task: str) -> None:
    if not entries:
        return
    modelo = (
        settings.embed_model
        if settings.embedding_provider == "gemini"
        else settings.ollama_embed_model
    )
    with sqlite3.connect(_db_path()) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO embedding_cache
                (key, provider, model, task, dim, vector)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    key,
                    settings.embedding_provider,
                    modelo,
                    task,
                    settings.embed_dim,
                    json.dumps(vector),
                )
                for key, vector in entries
            ],
        )


def cache_stats() -> dict[str, int]:
    with sqlite3.connect(_db_path()) as conn:
        n = conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0]
    return {"rows": int(n)}


async def _embed(texts: list[str], task: str) -> list[list[float]]:
    unicos = list(dict.fromkeys(texts))
    keys = {texto: _key(texto, task) for texto in unicos}
    cacheados = _lookup(list(keys.values()))

    faltantes = [texto for texto in unicos if keys[texto] not in cacheados]
    nuevos = 0
    for i in range(0, len(faltantes), 20):
        lote = faltantes[i : i + 20]
        vectores = await providers.embed_texts(lote, task)
        _store([(keys[texto], vector) for texto, vector in zip(lote, vectores)], task)
        for texto, vector in zip(lote, vectores):
            cacheados[keys[texto]] = vector
        nuevos += len(lote)

    logger.info(
        "Embeddings: %s textos, %s en caché, %s llamadas nuevas (%s).",
        len(unicos),
        len(unicos) - len(faltantes),
        nuevos,
        task,
    )
    return [cacheados[keys[texto]] for texto in texts]


async def embed_documents(texts: list[str]) -> list[list[float]]:
    return await _embed(texts, "RETRIEVAL_DOCUMENT")


async def embed_query(text: str) -> list[float]:
    return (await _embed([text], "RETRIEVAL_QUERY"))[0]
