# Asistente de Workday (demo) · Reto Megalabs

Chatbot de consultas sobre Workday para Megalabs. Responde en español, adapta la respuesta al perfil de quien pregunta (colaborador, líder o partner de Personas & Cultura), cita las guías y dice "no sé" cuando la información no está.

Todo el contenido es sintético: las guías de `docs/` las escribí para la demo, no salen de Megalabs.

Informe del proyecto: [`informe.pdf`](informe.pdf)

## Arranque

Necesitás Docker Desktop y una API key de Gemini (free tier alcanza).

```powershell
Copy-Item .env.example .env      # después editá .env y poné tu GEMINI_API_KEY
docker compose up -d --build
Start-Process http://localhost:8000/docs
```

La API queda en `http://localhost:8000`, Swagger en `/docs` y Postgres en el puerto `5433`. La primera vez indexa las guías solo; tarda unos segundos porque calcula 47 embeddings.

## Demo en Swagger

`POST /chat` tiene tres ejemplos precargados en el botón **Try it out**:

1. **Colaborador · proceso de vacaciones** → explica cómo arma la solicitud y qué código elegir.
2. **Líder · la misma pregunta** → misma pregunta, otra respuesta: bandeja de aprobaciones, plazos y delegación.
3. **Fuera de las guías** → "¿Cómo solicito una tarjeta corporativa?" responde con el texto de no sé y sin fuentes.

`POST /chat/stream` devuelve lo mismo por SSE. Para verlo en la terminal:

```powershell
curl.exe -N -X POST http://localhost:8000/chat/stream -H "Content-Type: application/json" --data-binary "@body.json"
```

El cuerpo va en `body.json`:

```json
{"perfil":"colaborador","pregunta":"¿Cómo funciona el proceso de vacaciones?","modo":"hibrido"}
```

Los eventos son `meta` (decisión y fuentes), `token` y `fin`.

## Cómo funciona

1. **Ingesta**: lee los `.md` de `docs/`, usa el frontmatter (`titulo`, `perfil`, `modulo`), corta por secciones H2 y por tamaño (máx. 900 caracteres, solape 120).
2. **Embeddings**: `gemini-embedding-001` a 768 dimensiones. Cada vector se guarda en una caché SQLite, así reindexar no vuelve a pagar la llamada.
3. **Búsqueda híbrida**: top 20 por similitud coseno (pgvector/HNSW) + top 20 por full-text en español (`tsvector` + `ts_rank_cd`), fusionados con Reciprocal Rank Fusion (`k=60`). Queda top 5. El filtro de perfil es `perfil IN (perfil_del_usuario, 'todos')`.
4. **Grafo LangGraph**: `retrieve → grade → generate | no_se`. El grader compara la mejor similitud contra el umbral (0.68); si no pasa, corta sin llamar al LLM.
5. **Generación**: `gemini-3.5-flash-lite` con instrucciones por perfil y obligación de citar `[n]`.

## Reindexar

`POST /admin/reindex` vuelve a leer `docs/` y reconstruye el índice. Es solo para la demo (sin auth): simula que P&C agrega o quita una guía. Los vectores ya calculados se reutilizan desde la caché.

## Evaluación

El dataset está en `eval/dataset.jsonl`: 10 preguntas, 8 respondibles y 2 que no están en las guías. Cada respondible se corre en modo vectorial y en modo híbrido, y se mide con Ragas:

- **faithfulness**: si la respuesta se sostiene en el contexto recuperado.
- **context precision with reference**: si los chunks recuperados son relevantes.

Las dos preguntas sin respuesta se evalúan aparte: se cuenta si el bot abstuvo correctamente.

```powershell
docker compose exec -T api python -m eval.run_eval
```

Tarda porque el free tier de Gemini limita requests: el runner espacia cada llamada al juez (6 segundos por defecto, `EVAL_SLEEP_SECONDS`). Los resultados quedan en `eval/results/resultados.json` y el resumen en `eval/results/resumen.md`. Las métricas ya calculadas se cachean en `eval/results/ragas_cache.json`, y cada ítem completo se salta en la siguiente corrida, así que se puede cortar y retomar.

El juez es `gemini-3.1-flash-lite` porque `gemini-3.6-flash` tiene un tope de 20 requests por día en el free tier, insuficiente para 16 evaluaciones.

Además de Ragas hay una medición de recuperación que no usa juez:

```powershell
docker compose exec -T api python -m eval.retrieval_eval
```

Calcula hit@5, MRR y qué proporción del top 5 viene del archivo correcto. Con 8 guías y 47 chunks da 8/8 y MRR 1,0 en los dos modos: el corpus es demasiado fácil para discriminar. Eso está explicado en el informe.

Para calibrar el umbral hay un script aparte con 20 casos dentro y fuera de las guías:

```powershell
docker compose exec -T api python scripts/calibrate.py
```

## Estructura

```
app/
  main.py        endpoints, SSE y Swagger
  graph.py       grafo LangGraph
  retrieval.py   vectorial + full-text + RRF
  ingest.py      frontmatter, chunking y reindexado
  embeddings.py  caché SQLite de embeddings
  providers.py   Gemini (y Ollama como plan B)
  prompts.py     system prompt e instrucciones por perfil
  config.py      settings
docs/            guías sintéticas
eval/            dataset, runner, recuperación y resultados
scripts/         calibración del umbral
db/init.sql      extensión pgvector
```

## Notas

- El `.env` no se commitea. `.env.example` tiene las variables con valores de ejemplo.
- `EMBEDDING_PROVIDER=ollama` y `LLM_PROVIDER=ollama` cambian a un modelo local. Está implementado pero no lo probé en esta máquina.
- El umbral 0.68 salió de correr `scripts/calibrate.py` sobre estos documentos. Si cambian las guías, hay que recalibrar.
