import asyncio
import hashlib
import logging
import re
import sys
import unicodedata
from pathlib import Path

import frontmatter

from .config import settings
from .db import close_pool, count_chunks, ensure_schema, get_pool, init_pool
from .embeddings import cache_stats, embed_documents, init_cache

logger = logging.getLogger(__name__)

PERFILES_VALIDOS = {"colaborador", "lider", "partner", "todos"}


def _sin_acentos(texto: str) -> str:
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", texto)
        if not unicodedata.combining(c)
    )


def _perfil(valor: str) -> str:
    perfil = _sin_acentos(str(valor).strip().lower())
    if perfil not in PERFILES_VALIDOS:
        raise ValueError(
            f"Perfil inválido: {valor!r}. Usá colaborador, lider, partner o todos."
        )
    return perfil


def _vec_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Separa el Markdown por encabezados H2. El H1 se descarta porque el
    título ya viene del frontmatter."""
    secciones: list[tuple[str, str]] = []
    actual = "General"
    buffer: list[str] = []

    for linea in body.splitlines():
        limpia = linea.rstrip()
        if limpia.startswith("## "):
            texto = "\n".join(buffer).strip()
            if texto:
                secciones.append((actual, texto))
            actual = limpia[3:].strip()
            buffer = []
        elif limpia.startswith("# "):
            continue
        else:
            buffer.append(linea)

    texto = "\n".join(buffer).strip()
    if texto:
        secciones.append((actual, texto))
    return secciones


def split_long(texto: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Parte por párrafos y, si hace falta, por oraciones. Mantiene un solape
    chico para no cortar una idea justo en el borde."""
    texto = texto.strip()
    if len(texto) <= max_chars:
        return [texto]

    parrafos = [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]
    piezas: list[str] = []
    for parrafo in parrafos:
        if len(parrafo) <= max_chars:
            piezas.append(parrafo)
            continue
        for oracion in re.split(r"(?<=[.!?])\s+", parrafo):
            if len(oracion) <= max_chars:
                piezas.append(oracion)
            else:
                piezas.extend(
                    oracion[i : i + max_chars]
                    for i in range(0, len(oracion), max_chars)
                )

    chunks: list[str] = []
    actual = ""
    for pieza in piezas:
        if not actual:
            actual = pieza
        elif len(actual) + len(pieza) + 2 <= max_chars:
            actual = f"{actual}\n\n{pieza}"
        else:
            chunks.append(actual)
            cola = actual[-overlap:]
            if " " in cola:
                cola = cola[cola.find(" ") + 1 :]
            actual = f"{cola}\n\n{pieza}".strip()
    if actual:
        chunks.append(actual)
    return chunks


def chunk_doc(titulo: str, body: str) -> list[dict]:
    chunks: list[dict] = []
    indice = 0
    for seccion, texto in split_sections(body):
        for pieza in split_long(texto):
            if len(pieza.strip()) < 40:
                continue
            chunks.append(
                {
                    "titulo": titulo,
                    "seccion": seccion,
                    "chunk_index": indice,
                    "contenido": pieza.strip(),
                }
            )
            indice += 1
    return chunks


def load_docs() -> list[dict]:
    docs_dir = Path(settings.docs_dir)
    if not docs_dir.exists():
        raise RuntimeError(f"No existe la carpeta de guías: {docs_dir}")

    docs: list[dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        post = frontmatter.load(path)
        meta = post.metadata
        if not meta.get("titulo"):
            raise ValueError(f"{path.name}: falta 'titulo' en el frontmatter.")
        if not meta.get("perfil"):
            raise ValueError(f"{path.name}: falta 'perfil' en el frontmatter.")
        if not meta.get("modulo"):
            raise ValueError(f"{path.name}: falta 'modulo' en el frontmatter.")

        titulo = str(meta["titulo"]).strip()
        chunks = chunk_doc(titulo, post.content)
        if not chunks:
            logger.warning("%s no generó chunks, lo salto.", path.name)
            continue
        docs.append(
            {
                "archivo": path.name,
                "doc_id": path.stem,
                "titulo": titulo,
                "modulo": str(meta["modulo"]).strip().lower(),
                "perfil": _perfil(meta["perfil"]),
                "chunks": chunks,
            }
        )

    if not docs:
        raise RuntimeError(f"No encontré guías .md en {docs_dir}")
    return docs


def docs_fingerprint() -> str:
    h = hashlib.sha256()
    for path in sorted(Path(settings.docs_dir).glob("*.md")):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


async def ingest_all(force: bool = False) -> dict:
    init_cache()
    docs = load_docs()
    fingerprint = docs_fingerprint()
    chunks_actuales = await count_chunks()

    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT value FROM ingest_meta WHERE key = 'docs_hash'"
            )
            fila = await cur.fetchone()

    if not force and chunks_actuales > 0 and fila and fila["value"] == fingerprint:
        logger.info("Guías sin cambios; no reindexo.")
        return {
            "skipped": True,
            "docs": len(docs),
            "chunks": chunks_actuales,
            "cache_rows_before": cache_stats()["rows"],
            "cache_rows_after": cache_stats()["rows"],
            "mensaje": "Sin cambios en docs/; se mantiene el índice.",
        }

    filas: list[dict] = []
    for doc in docs:
        for chunk in doc["chunks"]:
            filas.append(
                {
                    "archivo": doc["archivo"],
                    "doc_id": doc["doc_id"],
                    "titulo": doc["titulo"],
                    "modulo": doc["modulo"],
                    "perfil": doc["perfil"],
                    "seccion": chunk["seccion"],
                    "chunk_index": chunk["chunk_index"],
                    "contenido": chunk["contenido"],
                }
            )

    antes = cache_stats()["rows"]
    textos = [
        f"{f['titulo']}\nSección: {f['seccion']}\n{f['contenido']}" for f in filas
    ]
    vectores = await embed_documents(textos)
    despues = cache_stats()["rows"]

    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("TRUNCATE chunks RESTART IDENTITY")
            for fila, vector in zip(filas, vectores):
                await cur.execute(
                    """
                    INSERT INTO chunks (
                        archivo, doc_id, titulo, modulo, perfil,
                        seccion, chunk_index, contenido, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    """,
                    (
                        fila["archivo"],
                        fila["doc_id"],
                        fila["titulo"],
                        fila["modulo"],
                        fila["perfil"],
                        fila["seccion"],
                        fila["chunk_index"],
                        fila["contenido"],
                        _vec_literal(vector),
                    ),
                )
            await cur.execute(
                """
                INSERT INTO ingest_meta (key, value, updated_at)
                VALUES ('docs_hash', %s, now())
                ON CONFLICT (key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = now()
                """,
                (fingerprint,),
            )
        await conn.commit()

    logger.info(
        "Ingesta lista: %s guías, %s chunks, %s vectores nuevos.",
        len(docs),
        len(filas),
        despues - antes,
    )
    return {
        "skipped": False,
        "docs": len(docs),
        "chunks": len(filas),
        "cache_rows_before": antes,
        "cache_rows_after": despues,
        "mensaje": f"Indexadas {len(docs)} guías en {len(filas)} chunks.",
    }


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    await init_pool()
    await ensure_schema()
    stats = await ingest_all(force="--force" in sys.argv)
    print(stats)
    await close_pool()


if __name__ == "__main__":
    asyncio.run(_main())
