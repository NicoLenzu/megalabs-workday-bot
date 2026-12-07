import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.db import close_pool, ensure_schema, init_pool
from app.embeddings import init_cache
from app.retrieval import retrieve

CASOS = [
    ("colaborador", "¿Cómo funciona el proceso de vacaciones?", True),
    ("lider", "¿Cómo funciona el proceso de vacaciones?", True),
    ("partner", "¿Cómo funciona el proceso de vacaciones?", True),
    ("colaborador", "¿Cómo solicito vacaciones en Workday y qué código de ausencia tengo que elegir?", True),
    ("colaborador", "¿Dónde encuentro mi recibo de sueldo y cuántos meses puedo consultar?", True),
    ("colaborador", "¿Qué hago si no estoy de acuerdo con mi evaluación de desempeño?", True),
    ("lider", "¿Cómo apruebo una solicitud de vacaciones de alguien de mi equipo?", True),
    ("lider", "¿Cómo asigno un aumento en el ciclo de mérito?", True),
    ("lider", "¿Qué pasa si no apruebo una solicitud en tres días hábiles?", True),
    ("partner", "¿Cómo configuro un plan de ausencias para Uruguay?", True),
    ("partner", "¿Qué documentación es obligatoria para crear una requisición?", True),
    ("todos", "¿Cómo ingreso a Workday con MFA?", True),
    ("colaborador", "¿Cómo solicito una tarjeta corporativa?", False),
    ("lider", "¿Cuál es la política de viáticos para viajes internacionales?", False),
    ("colaborador", "¿Cuántos días de licencia por paternidad corresponden?", False),
    ("lider", "¿Cómo pido el reembolso de un curso de inglés?", False),
    ("partner", "¿Cuál es el procedimiento para despedir a alguien?", False),
    ("colaborador", "¿Cómo reservo una sala de reuniones?", False),
    ("lider", "¿Cómo cambio la banda salarial de un puesto?", False),
    ("partner", "¿Cómo se integra Workday con SAP?", False),
]


async def main() -> None:
    await init_pool()
    await ensure_schema()
    init_cache()

    filas = []
    for perfil, pregunta, esperado in CASOS:
        resultado = await retrieve(pregunta, perfil, modo="hibrido")
        top = resultado["filas"][0] if resultado["filas"] else None
        fila = {
            "perfil": perfil,
            "pregunta": pregunta,
            "esperado": "responde" if esperado else "no_se",
            "mejor_sim": resultado["mejor_sim"],
            "decision": "responde" if resultado["mejor_sim"] >= settings.min_sim else "no_se",
            "top": f"{top['archivo']} / {top['seccion']}" if top else "(sin filas)",
            "n_vector": resultado["n_vector"],
            "n_fts": resultado["n_fts"],
        }
        filas.append(fila)
        print(
            f"{fila['esperado']:>8} | {fila['decision']:>7} | "
            f"{fila['mejor_sim']:.4f} | {perfil:>11} | {pregunta[:60]}"
        )
        print(f"         top: {fila['top']}")

    dentro = [f["mejor_sim"] for f in filas if f["esperado"] == "responde"]
    fuera = [f["mejor_sim"] for f in filas if f["esperado"] == "no_se"]
    print("\nDentro: min", min(dentro), "max", max(dentro))
    print("Fuera:  min", min(fuera), "max", max(fuera))
    print("Umbral actual:", settings.min_sim)

    salida = Path("eval/results/calibracion.json")
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding="utf-8")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
