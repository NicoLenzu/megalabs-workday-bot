import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import httpx
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithReference, Faithfulness

from app.config import settings
from app.db import close_pool, ensure_schema, init_pool
from app.embeddings import init_cache
from app.graph import run_chat
from app.prompts import NO_SE

RAIZ = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "results"
DATASET = RAIZ / "dataset.jsonl"
MODOS = ["vectorial", "hibrido"]


class Limitador:
    """Espacia cada request al juez. Ragas hace varias llamadas por métrica;
    sin esto, el free tier de Gemini devuelve 429."""

    def __init__(self, segundos: float):
        self.segundos = segundos
        self.lock = asyncio.Lock()
        self.proximo = 0.0

    async def esperar(self):
        async with self.lock:
            ahora = time.monotonic()
            espera = self.proximo - ahora
            if espera > 0:
                await asyncio.sleep(espera)
            self.proximo = max(ahora, self.proximo) + self.segundos


def cargar_dataset() -> list[dict]:
    items = []
    with DATASET.open(encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                items.append(json.loads(linea))
    return items


def clave_cache(item: dict, modo: str, metrica: str, respuesta: str, contextos: list[str]) -> str:
    raw = json.dumps(
        {
            "id": item["id"],
            "modo": modo,
            "metrica": metrica,
            "modelo": settings.eval_judge_model,
            "respuesta": respuesta,
            "contextos": contextos,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def con_reintentos(coro_factory, intentos: int = 4):
    for intento in range(1, intentos + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if intento == intentos:
                raise
            espera = 10 * intento
            print(f"  error ({exc}); reintento {intento}/{intentos} en {espera}s")
            await asyncio.sleep(espera)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--modos", default="vectorial,hibrido")
    parser.add_argument("--ids", default="")
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    modos = [m.strip() for m in args.modos.split(",") if m.strip()]
    items = cargar_dataset()
    if args.ids:
        pedidos = {i.strip() for i in args.ids.split(",") if i.strip()}
        items = [i for i in items if i["id"] in pedidos]
    if args.limit:
        items = items[: args.limit]

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    cache_path = RESULTADOS / "ragas_cache.json"
    cache: dict = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    await init_pool()
    await ensure_schema()
    init_cache()

    limitador = Limitador(settings.eval_sleep_seconds)

    async def hook_request(request):
        await limitador.esperar()

    http_client = httpx.AsyncClient(
        timeout=120, event_hooks={"request": [hook_request]}
    )
    client = AsyncOpenAI(
        api_key=settings.gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=http_client,
        max_retries=5,
    )
    juez = llm_factory(settings.eval_judge_model, provider="openai", client=client)
    metricas = {
        "faithfulness": Faithfulness(llm=juez),
        "context_precision": ContextPrecisionWithReference(llm=juez),
    }

    salida = RESULTADOS / "resultados.json"
    orden = {i["id"]: n for n, i in enumerate(cargar_dataset())}

    previos: dict[tuple[str, str], dict] = {}
    if salida.exists() and not args.fresh:
        for fila in json.loads(salida.read_text(encoding="utf-8")):
            previos[(fila["id"], fila["modo"])] = fila

    def volcar() -> None:
        filas = sorted(
            previos.values(),
            key=lambda f: (orden.get(f["id"], 99), MODOS.index(f["modo"])),
        )
        salida.write_text(
            json.dumps(filas, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    for item in items:
        for modo in modos:
            previo = previos.get((item["id"], modo))
            if previo and _completa(previo):
                print(f"[{item['id']}] {modo} · ya estaba, salto")
                continue

            print(f"[{item['id']}] {modo} · {item['pregunta']}")
            inicio = time.monotonic()
            estado = await con_reintentos(
                lambda: run_chat(
                    item["perfil"], item["pregunta"], modo, emitir=False
                )
            )
            latencia = round(time.monotonic() - inicio, 2)
            fila = {
                "id": item["id"],
                "perfil": item["perfil"],
                "modo": modo,
                "pregunta": item["pregunta"],
                "answerable": item["answerable"],
                "ground_truth": item["ground_truth"],
                "respuesta": estado["respuesta"],
                "decision": estado["decision"],
                "mejor_similitud": estado["mejor_sim"],
                "contextos": estado["contextos"],
                "fuentes": estado["fuentes"],
                "latencia_s": latencia,
                "metricas": {},
            }

            if item["answerable"] and not args.no_ragas:
                for nombre, metrica in metricas.items():
                    key = clave_cache(
                        item, modo, nombre, fila["respuesta"], fila["contextos"]
                    )
                    if key in cache:
                        fila["metricas"][nombre] = cache[key]
                        continue
                    try:
                        if nombre == "faithfulness":
                            res = await con_reintentos(
                                lambda: metrica.ascore(
                                    user_input=item["pregunta"],
                                    response=fila["respuesta"],
                                    retrieved_contexts=fila["contextos"],
                                )
                            )
                        else:
                            res = await con_reintentos(
                                lambda: metrica.ascore(
                                    user_input=item["pregunta"],
                                    reference=item["ground_truth"],
                                    retrieved_contexts=fila["contextos"],
                                )
                            )
                        valor = round(float(res.value), 4)
                        fila["metricas"][nombre] = valor
                        cache[key] = valor
                        cache_path.write_text(
                            json.dumps(cache, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        print(f"  {nombre}: {valor}")
                    except Exception as exc:
                        fila["metricas"][nombre] = {"error": str(exc)}
                        print(f"  {nombre}: ERROR {exc}")

            if not item["answerable"]:
                fila["abstencion_ok"] = estado["decision"] == "no_se"
                fila["abstencion_texto_ok"] = NO_SE[:40] in estado["respuesta"]

            previos[(item["id"], modo)] = fila
            volcar()
            print(
                f"  decision={fila['decision']} sim={fila['mejor_similitud']} "
                f"latencia={latencia}s"
            )

    await close_pool()
    print("\nListo. Resultados en", salida)
    imprimir_resumen(list(previos.values()))


def _completa(fila: dict) -> bool:
    if not fila.get("answerable"):
        return "abstencion_ok" in fila
    return all(
        isinstance(fila["metricas"].get(m), (int, float))
        for m in ("faithfulness", "context_precision")
    )


def _promedio(valores: list[float]) -> float | None:
    return round(sum(valores) / len(valores), 4) if valores else None


def imprimir_resumen(resultados: list[dict]) -> None:
    lineas = [
        "| Modo | Métrica | Promedio | n |",
        "|---|---|---|---|",
    ]
    for modo in MODOS:
        filas = [r for r in resultados if r["modo"] == modo]
        for metrica in ("faithfulness", "context_precision"):
            valores = [
                r["metricas"][metrica]
                for r in filas
                if isinstance(r["metricas"].get(metrica), (int, float))
            ]
            lineas.append(
                f"| {modo} | {metrica} | {_promedio(valores)} | {len(valores)} |"
            )
        no_resp = [r for r in filas if not r["answerable"]]
        if no_resp:
            ok = sum(1 for r in no_resp if r.get("abstencion_ok"))
            lineas.append(
                f"| {modo} | abstención correcta | {ok}/{len(no_resp)} | {len(no_resp)} |"
            )
    tabla = "\n".join(lineas)
    print("\n" + tabla)
    (RESULTADOS / "resumen.md").write_text(tabla + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
