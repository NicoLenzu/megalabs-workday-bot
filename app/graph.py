import logging
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .config import settings
from .prompts import NO_SE, build_prompt
from .providers import generate_stream
from .retrieval import build_fuentes, retrieve

logger = logging.getLogger(__name__)


class Estado(TypedDict, total=False):
    perfil: str
    pregunta: str
    modo: str
    emitir: bool
    filas: list[dict]
    contextos: list[str]
    fuentes: list[dict]
    mejor_sim: float
    decision: str
    respuesta: str


async def nodo_retrieve(estado: Estado) -> dict:
    resultado = await retrieve(
        estado["pregunta"], estado["perfil"], estado.get("modo", "hibrido")
    )
    return {
        "filas": resultado["filas"],
        "contextos": resultado["contextos"],
        "mejor_sim": resultado["mejor_sim"],
    }


def nodo_grade(estado: Estado) -> dict:
    hay_contexto = bool(estado.get("filas"))
    pasa_umbral = float(estado.get("mejor_sim", 0.0)) >= settings.min_sim
    decision = "responder" if hay_contexto and pasa_umbral else "no_se"
    fuentes = (
        build_fuentes(estado["filas"], estado.get("modo", "hibrido"))
        if decision == "responder"
        else []
    )

    if estado.get("emitir"):
        get_stream_writer()(
            {
                "tipo": "meta",
                "decision": decision,
                "fuentes": fuentes,
                "mejor_similitud": estado.get("mejor_sim", 0.0),
                "umbral": settings.min_sim,
            }
        )

    return {"decision": decision, "fuentes": fuentes}


def ruta_grade(estado: Estado) -> str:
    return "generate" if estado["decision"] == "responder" else "no_se"


async def nodo_generate(estado: Estado) -> dict:
    system, prompt = build_prompt(
        estado["perfil"], estado["pregunta"], estado["contextos"]
    )
    partes: list[str] = []
    writer = get_stream_writer() if estado.get("emitir") else None

    async for token in generate_stream(system, prompt):
        partes.append(token)
        if writer:
            writer({"tipo": "token", "texto": token})

    respuesta = "".join(partes).strip()
    if not respuesta:
        respuesta = (
            "No pude generar una respuesta con las guías disponibles. "
            "Probá de nuevo o consultá a Personas & Cultura."
        )
        if writer:
            writer({"tipo": "token", "texto": respuesta})
    return {"respuesta": respuesta}


def nodo_no_se(estado: Estado) -> dict:
    if estado.get("emitir"):
        get_stream_writer()({"tipo": "token", "texto": NO_SE})
    return {"respuesta": NO_SE}


def _construir_grafo():
    builder = StateGraph(Estado)
    builder.add_node("retrieve", nodo_retrieve)
    builder.add_node("grade", nodo_grade)
    builder.add_node("generate", nodo_generate)
    builder.add_node("no_se", nodo_no_se)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade", ruta_grade, {"generate": "generate", "no_se": "no_se"}
    )
    builder.add_edge("generate", END)
    builder.add_edge("no_se", END)
    return builder.compile()


graph = _construir_grafo()


async def run_chat(
    perfil: str, pregunta: str, modo: str = "hibrido", emitir: bool = False
) -> dict:
    return await graph.ainvoke(
        {
            "perfil": perfil,
            "pregunta": pregunta,
            "modo": modo,
            "emitir": emitir,
        }
    )


async def stream_chat(perfil: str, pregunta: str, modo: str = "hibrido"):
    async for evento in graph.astream(
        {
            "perfil": perfil,
            "pregunta": pregunta,
            "modo": modo,
            "emitir": True,
        },
        stream_mode="custom",
    ):
        yield evento
