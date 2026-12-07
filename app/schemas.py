from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Perfil(str, Enum):
    colaborador = "colaborador"
    lider = "lider"
    partner = "partner"


class Modo(str, Enum):
    hibrido = "hibrido"
    vectorial = "vectorial"


class ChatRequest(BaseModel):
    perfil: Perfil = Field(
        ...,
        description="Perfil del usuario. Define qué guías puede ver.",
    )
    pregunta: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Pregunta en español sobre Workday.",
    )
    modo: Modo = Field(
        Modo.hibrido,
        description="Solo para la demo: compara búsqueda híbrida contra vectorial.",
    )


class Fuente(BaseModel):
    archivo: str
    titulo: str
    modulo: str
    perfil: str
    seccion: str
    chunk_index: int
    score: float = Field(..., description="Score de ranking (RRF o similitud).")
    similitud: float = Field(..., description="Similitud coseno contra la pregunta.")
    extracto: str


class ChatResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "respuesta": "Para solicitar vacaciones entrá a Workday > Menú > Ausencias...",
                "fuentes": [
                    {
                        "archivo": "01-ausencias-colaborador.md",
                        "titulo": "Ausencias: solicitud y saldo",
                        "modulo": "ausencias",
                        "perfil": "colaborador",
                        "seccion": "Cómo funciona el proceso de vacaciones",
                        "chunk_index": 1,
                        "score": 0.032,
                        "similitud": 0.78,
                        "extracto": "Workday > Menú > Ausencias > Solicitar ausencia...",
                    }
                ],
                "decision": "responder",
                "mejor_similitud": 0.78,
            }
        }
    )

    respuesta: str
    fuentes: list[Fuente]
    decision: Literal["responder", "no_se"]
    mejor_similitud: float


class ReindexResponse(BaseModel):
    skipped: bool
    docs: int
    chunks: int
    cache_rows_before: int
    cache_rows_after: int
    mensaje: str
