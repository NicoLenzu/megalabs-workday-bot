import json
import logging
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI
from fastapi.responses import RedirectResponse, StreamingResponse

from .config import settings
from .db import close_pool, count_chunks, ensure_schema, get_pool, init_pool
from .embeddings import init_cache
from .graph import run_chat, stream_chat
from .ingest import ingest_all
from .schemas import ChatRequest, ChatResponse, ReindexResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_pool()
    await ensure_schema()
    init_cache()
    if settings.ingest_on_startup:
        try:
            stats = await ingest_all()
            logger.info("Ingesta: %s", stats["mensaje"])
        except Exception:
            logger.exception("Falló la ingesta automática.")
            if await count_chunks() == 0:
                raise
    yield
    await close_pool()


app = FastAPI(
    title="Megalabs · Asistente de Workday (demo)",
    version="0.1.0",
    description=(
        "Demo local para el reto de Megalabs. Responde preguntas de Workday "
        "en español según el perfil, cita las guías y dice 'no sé' cuando la "
        "información no está. Todo el contenido es sintético."
    ),
    lifespan=lifespan,
    openapi_tags=[
        {"name": "chat", "description": "Preguntas y streaming SSE."},
        {"name": "admin", "description": "Reindexado de guías (demo, sin auth)."},
        {"name": "salud", "description": "Estado del servicio."},
    ],
)

EJEMPLOS_CHAT = {
    "colaborador": {
        "summary": "Colaborador · proceso de vacaciones",
        "value": {
            "perfil": "colaborador",
            "pregunta": "¿Cómo funciona el proceso de vacaciones?",
            "modo": "hibrido",
        },
    },
    "lider": {
        "summary": "Líder · la misma pregunta, otra guía",
        "value": {
            "perfil": "lider",
            "pregunta": "¿Cómo funciona el proceso de vacaciones?",
            "modo": "hibrido",
        },
    },
    "fuera_de_guias": {
        "summary": "Fuera de las guías · tiene que decir no sé",
        "value": {
            "perfil": "colaborador",
            "pregunta": "¿Cómo solicito una tarjeta corporativa?",
            "modo": "hibrido",
        },
    },
}


def _sse(evento: str, data: dict) -> str:
    return f"event: {evento}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/", include_in_schema=False)
async def raiz():
    return RedirectResponse("/docs")


@app.get("/health", tags=["salud"])
async def health():
    async with get_pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 AS ok")
            await cur.fetchone()
    return {
        "status": "ok",
        "chunks": await count_chunks(),
        "modelo": settings.gemini_model,
        "embedding": settings.embed_model,
        "umbral": settings.min_sim,
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["chat"],
    summary="Preguntar al asistente",
    response_description="Respuesta, fuentes citadas y decisión del grader.",
)
async def chat(
    req: ChatRequest = Body(..., openapi_examples=EJEMPLOS_CHAT),
):
    estado = await run_chat(
        req.perfil.value, req.pregunta, req.modo.value, emitir=False
    )
    return ChatResponse(
        respuesta=estado["respuesta"],
        fuentes=estado["fuentes"],
        decision=estado["decision"],
        mejor_similitud=estado["mejor_sim"],
    )


@app.post(
    "/chat/stream",
    tags=["chat"],
    summary="Preguntar con streaming SSE",
    description=(
        "Devuelve `event: meta` con las fuentes y la decisión, después "
        "`event: token` por cada fragmento y `event: fin` con la respuesta "
        "completa. Probalo con `curl -N`."
    ),
)
async def chat_stream(
    req: ChatRequest = Body(..., openapi_examples=EJEMPLOS_CHAT),
):
    async def eventos():
        acumulado: list[str] = []
        fuentes: list[dict] = []
        decision = "responder"
        mejor = 0.0
        try:
            async for evento in stream_chat(
                req.perfil.value, req.pregunta, req.modo.value
            ):
                tipo = evento.get("tipo")
                if tipo == "meta":
                    fuentes = evento.get("fuentes", [])
                    decision = evento.get("decision", "responder")
                    mejor = evento.get("mejor_similitud", 0.0)
                    yield _sse("meta", evento)
                elif tipo == "token":
                    acumulado.append(evento.get("texto", ""))
                    yield _sse("token", evento)
            yield _sse(
                "fin",
                {
                    "respuesta": "".join(acumulado).strip(),
                    "fuentes": fuentes,
                    "decision": decision,
                    "mejor_similitud": mejor,
                },
            )
        except Exception as exc:
            logger.exception("Error en /chat/stream")
            yield _sse("error", {"detalle": str(exc)})

    return StreamingResponse(
        eventos(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/admin/reindex",
    response_model=ReindexResponse,
    tags=["admin"],
    summary="Reindexar las guías de docs/",
    description=(
        "Demo sin auth: P&C deja o quita archivos .md en docs/ y llama este "
        "endpoint. Los embeddings ya calculados se reutilizan desde la caché."
    ),
)
async def reindex():
    stats = await ingest_all(force=True)
    return ReindexResponse(**stats)
