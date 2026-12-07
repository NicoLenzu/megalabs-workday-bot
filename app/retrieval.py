import logging
import re

from .config import settings
from .db import get_pool
from .embeddings import embed_query

logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
    "ante", "antes", "como", "con", "contra", "cual", "cuales", "cuando",
    "de", "del", "desde", "donde", "dos", "el", "ella", "ellas", "ellos",
    "en", "entre", "era", "es", "esa", "ese", "eso", "esta", "este", "esto",
    "estos", "fue", "ha", "hasta", "hay", "la", "las", "le", "les", "lo",
    "los", "mas", "me", "mi", "mis", "mucho", "muy", "no", "nos", "o", "para",
    "pero", "poco", "por", "porque", "que", "quien", "se", "sin", "sobre",
    "son", "su", "sus", "te", "tengo", "tiene", "todo", "todos", "tu", "tus",
    "un", "una", "unas", "uno", "unos", "y", "ya", "yo", "pido", "puedo",
    "hago", "hacer", "workday", "megalabs",
}

TOKEN_RE = re.compile(r"[0-9a-záéíóúüñ]+", re.IGNORECASE)


def build_tsquery(pregunta: str) -> str:
    """Arma una consulta OR. El recall importa más que la precisión porque
    después RRF ordena; si uso AND, una palabra que no está en la guía
    (por ejemplo 'pido' contra 'solicitar') deja la lista vacía."""
    vistos: set[str] = set()
    terminos: list[str] = []
    for palabra in TOKEN_RE.findall(pregunta.lower()):
        if len(palabra) < 3 or palabra in STOPWORDS or palabra in vistos:
            continue
        vistos.add(palabra)
        terminos.append(palabra)
    return " | ".join(terminos)


def _vec_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"


def _extracto(texto: str, max_chars: int = 260) -> str:
    plano = re.sub(r"\s+", " ", texto).strip()
    return plano[:max_chars] + ("..." if len(plano) > max_chars else "")


def build_fuentes(filas: list[dict], modo: str) -> list[dict]:
    fuentes = []
    for fila in filas:
        score = fila["similitud"] if modo == "vectorial" else fila["rrf"]
        fuentes.append(
            {
                "archivo": fila["archivo"],
                "titulo": fila["titulo"],
                "modulo": fila["modulo"],
                "perfil": fila["perfil"],
                "seccion": fila["seccion"],
                "chunk_index": fila["chunk_index"],
                "score": round(float(score), 6),
                "similitud": round(float(fila["similitud"]), 4),
                "extracto": _extracto(fila["contenido"]),
            }
        )
    return fuentes


async def _buscar_vectorial(pregunta_vec: str, perfiles: list[str]) -> list[dict]:
    sql = """
        SELECT id, archivo, titulo, modulo, perfil, seccion, chunk_index,
               contenido,
               1 - (embedding <=> %s::vector) AS similitud
        FROM chunks
        WHERE perfil = ANY(%s)
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                sql,
                (pregunta_vec, perfiles, pregunta_vec, settings.candidates),
            )
            return list(await cur.fetchall())


async def _buscar_fulltext(
    pregunta: str, pregunta_vec: str, perfiles: list[str]
) -> list[dict]:
    tsquery = build_tsquery(pregunta)
    if not tsquery:
        return []
    sql = """
        SELECT id, archivo, titulo, modulo, perfil, seccion, chunk_index,
               contenido,
               1 - (embedding <=> %s::vector) AS similitud,
               ts_rank_cd(tsv, to_tsquery('spanish', %s)) AS rank
        FROM chunks
        WHERE perfil = ANY(%s)
          AND tsv @@ to_tsquery('spanish', %s)
        ORDER BY rank DESC
        LIMIT %s
    """
    try:
        async with get_pool().connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    sql,
                    (pregunta_vec, tsquery, perfiles, tsquery, settings.candidates),
                )
                return list(await cur.fetchall())
    except Exception as exc:
        logger.warning("Full-text falló (%s); sigo solo con vectorial.", exc)
        return []


def _rrf(vector: list[dict], fulltext: list[dict]) -> list[dict]:
    scores: dict[int, float] = {}
    datos: dict[int, dict] = {}

    for rank, fila in enumerate(vector, start=1):
        cid = fila["id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank)
        datos.setdefault(cid, fila)

    for rank, fila in enumerate(fulltext, start=1):
        cid = fila["id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank)
        datos.setdefault(cid, fila)

    ordenados = sorted(
        scores.items(),
        key=lambda item: (item[1], float(datos[item[0]]["similitud"])),
        reverse=True,
    )
    salida = []
    for cid, score in ordenados[: settings.top_k]:
        fila = dict(datos[cid])
        fila["rrf"] = score
        salida.append(fila)
    return salida


async def retrieve(pregunta: str, perfil: str, modo: str = "hibrido") -> dict:
    vector = await embed_query(pregunta)
    vector_literal = _vec_literal(vector)
    perfiles = [perfil, "todos"]

    vectoriales = await _buscar_vectorial(vector_literal, perfiles)
    mejor_sim = max((float(f["similitud"]) for f in vectoriales), default=0.0)

    if modo == "vectorial":
        filas = vectoriales[: settings.top_k]
        for fila in filas:
            fila["rrf"] = float(fila["similitud"])
        n_fts = 0
    else:
        fulltext = await _buscar_fulltext(pregunta, vector_literal, perfiles)
        if fulltext:
            mejor_sim = max(
                mejor_sim, max(float(f["similitud"]) for f in fulltext)
            )
        filas = _rrf(vectoriales, fulltext)
        n_fts = len(fulltext)

    contextos = [
        f"[{i}] {f['titulo']} | Sección: {f['seccion']}\n{f['contenido']}"
        for i, f in enumerate(filas, start=1)
    ]

    return {
        "filas": filas,
        "contextos": contextos,
        "mejor_sim": round(float(mejor_sim), 4),
        "n_vector": len(vectoriales),
        "n_fts": n_fts,
    }
