"""Métricas de recuperación que no dependen de un juez LLM.

Mide, para cada pregunta respondible, si el archivo correcto aparece en el
top 5, en qué posición, y cuántos de los 5 chunks vienen de ese archivo.
Corre contra la misma base que la API, sin llamar al modelo de generación.
"""

import argparse
import asyncio
import json
from pathlib import Path

from app.config import settings
from app.db import close_pool, ensure_schema, init_pool
from app.embeddings import init_cache
from app.retrieval import retrieve

RAIZ = Path(__file__).resolve().parent
DATASET = RAIZ / "dataset.jsonl"
SALIDA = RAIZ / "results" / "recuperacion.json"
MODOS = ["vectorial", "hibrido"]


def cargar() -> list[dict]:
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=settings.top_k)
    args = parser.parse_args()

    await init_pool()
    await ensure_schema()
    init_cache()

    filas: list[dict] = []
    for item in cargar():
        if not item["answerable"]:
            continue
        for modo in MODOS:
            resultado = await retrieve(item["pregunta"], item["perfil"], modo)
            archivos = [f["archivo"] for f in resultado["filas"][: args.k]]
            posiciones = [
                i for i, a in enumerate(archivos, start=1) if a == item["gold_archivo"]
            ]
            filas.append(
                {
                    "id": item["id"],
                    "perfil": item["perfil"],
                    "modo": modo,
                    "pregunta": item["pregunta"],
                    "gold": item["gold_archivo"],
                    "top": archivos,
                    "hit": bool(posiciones),
                    "rank": posiciones[0] if posiciones else None,
                    "del_gold": sum(1 for a in archivos if a == item["gold_archivo"]),
                    "mejor_sim": resultado["mejor_sim"],
                    "n_fts": resultado["n_fts"],
                }
            )
            print(
                f"[{item['id']}] {modo:9} hit={posiciones[0] if posiciones else '-'} "
                f"gold={sum(1 for a in archivos if a == item['gold_archivo'])}/{args.k} "
                f"sim={resultado['mejor_sim']}"
            )

    print("\n| Modo | Hit@5 | MRR | Chunks del archivo correcto |")
    print("|---|---|---|---|")
    for modo in MODOS:
        del_modo = [f for f in filas if f["modo"] == modo]
        hits = [f for f in del_modo if f["hit"]]
        mrr = sum(1.0 / f["rank"] for f in hits) / len(del_modo)
        pureza = sum(f["del_gold"] for f in del_modo) / (len(del_modo) * args.k)
        print(
            f"| {modo} | {len(hits)}/{len(del_modo)} | {mrr:.3f} | {pureza:.2f} |"
        )

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding="utf-8")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
