import asyncio
import logging

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .config import settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None


def get_pool() -> AsyncConnectionPool:
    if _pool is None:
        raise RuntimeError("El pool de Postgres no está inicializado.")
    return _pool


async def init_pool() -> AsyncConnectionPool:
    """Espera a Postgres y abre el pool. Compose ya espera el healthcheck,
    pero esto permite correr la API también fuera de Docker."""
    global _pool
    for intento in range(1, 31):
        try:
            conn = await psycopg.AsyncConnection.connect(
                settings.database_url, connect_timeout=3
            )
            await conn.close()
            break
        except Exception as exc:
            if intento == 30:
                raise RuntimeError(f"No pude conectar a Postgres: {exc}") from exc
            logger.info("Esperando Postgres (%s/30)...", intento)
            await asyncio.sleep(1)

    _pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={"row_factory": dict_row},
    )
    await _pool.open(wait=True, timeout=30)
    logger.info("Pool de Postgres listo.")
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def ensure_schema() -> None:
    dim = settings.embed_dim
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id BIGSERIAL PRIMARY KEY,
                    archivo TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    titulo TEXT NOT NULL,
                    modulo TEXT NOT NULL,
                    perfil TEXT NOT NULL,
                    seccion TEXT NOT NULL,
                    chunk_index INT NOT NULL,
                    contenido TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector(
                            'spanish',
                            titulo || ' ' || seccion || ' ' || contenido
                        )
                    ) STORED,
                    UNIQUE (archivo, chunk_index)
                )
                """
            )
            await cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                "ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            await cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)"
            )
            await cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_perfil_idx ON chunks (perfil)"
            )
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
        await conn.commit()
    logger.info("Esquema verificado (vector(%s)).", dim)


async def count_chunks() -> int:
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT count(*) AS n FROM chunks")
            row = await cur.fetchone()
            return int(row["n"]) if row else 0
