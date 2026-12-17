# local-docs-rag

Herramienta CLI ligera en Python que implementa un sistema **RAG (Retrieval-Augmented Generation)** 100 % local sobre documentación propia (`.txt`, `.md` y `.pdf`) usando **Google Gemini** (`google-genai`), sin bases de datos vectoriales externas ni dependencias con compilación nativa.

---

## ¿Qué problema resuelve?

Los modelos de lenguaje generalistas no conocen la documentación interna de una empresa (políticas de teletrabajo, guías de onboarding, manuales técnicos) y tienden a **alucinar** si se les pregunta sin contexto, o bien exceden límites de contexto/coste si se inyectan todos los documentos en cada prompt.

`local-docs-rag` resuelve este problema en dos fases:
1. **Indexación offline (`ingest.py`)**: fragmenta los documentos locales y calcula sus representaciones vectoriales (*embeddings*) una sola vez, guardándolas en `vector_store.json`.
2. **Consulta fundamentada (`main.py`)**: recupera únicamente los **Top-3** fragmentos más relevantes para la pregunta del usuario y fuerza al modelo Gemini (`temperature=0.1` + `system_instruction` estricta) a responder **solo** con esa evidencia y citando el archivo fuente.

---

## Arquitectura y flujo: Ingestión vs. Consulta

```text
================================================================================
FASE 1: INGESTIÓN OFFLINE (ingest.py)
================================================================================

  [docs/*.md, *.txt, *.pdf]
             |
             v
    Extracción de texto (UTF-8 / pypdf)
             |
             v
    Chunking configurable (600 chars, overlap 100 chars)
             |
             v
    Google Gemini API: client.models.embed_content
    (modelo: gemini-embedding-001, task_type="RETRIEVAL_DOCUMENT")
             |
             v
    [vector_store.json]  <-- { source, chunk_id, text, embedding[] }


================================================================================
FASE 2: CONSULTA INTERACTIVA (main.py)
================================================================================

  [Pregunta del usuario en CLI]
             |
             +------------------------------------------+
             |                                          |
             v                                          |
    Google Gemini API: embed_content                    |
    (task_type="RETRIEVAL_QUERY")                       |
             |                                          |
             v                                          |
    Similitud del coseno (librería estándar `math`)     |
    contra todos los vectores de [vector_store.json]    |
             |                                          |
             v                                          |
    Selección Top-3 fragmentos (mayor puntuación)       |
             |                                          |
             +--------------------+---------------------+
                                  |
                                  v
    Prompt = System Instruction estricta + Top-3 Chunks + Pregunta
                                  |
                                  v
    Google Gemini API: generate_content
    (modelo: gemini-3.5-flash-lite, temperature=0.1)
                                  |
                                  v
    Salida en terminal:
      - Respuesta con citas a la fuente
      - Top-3 fuentes + puntuación de similitud
      - Consumo de tokens (usage_metadata)
```

---

## ¿Cómo funciona la similitud del coseno?

Cada chunk y cada pregunta se transforman en un vector numérico $\vec{A}, \vec{B} \in \mathbb{R}^n$ donde vectores con direcciones cercanas representan significados semánticos similares.

La **similitud del coseno** mide el coseno del ángulo $\theta$ entre ambos vectores, independientemente de su longitud:

$$\text{similitud}(\vec{A}, \vec{B}) = \cos(\theta) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \, \|\vec{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \, \sqrt{\sum_{i=1}^{n} B_i^2}}$$

- **Valor cercano a `1.0`**: los vectores apuntan casi en la misma dirección (alta relevancia semántica).
- **Valor cercano a `0.0`**: los vectores son ortogonales (sin relación temática).
- **Implementación sin `numpy`**: en `main.py` se calcula directamente con `math.fsum` y `math.sqrt` de la librería estándar de Python, evitando compilaciones nativas y manteniendo el entorno minimalista.

---

## Estructura del proyecto

```text
local-docs-rag/
├── docs/
│   ├── politica_remoto.md
│   └── guia_onboarding.md
├── .env.example
├── .gitignore
├── ingest.py
├── main.py
├── README.md
└── requirements.txt
```

---

## Instalación y uso

1. **Crear y activar el entorno virtual** (ya creado en `.venv`):
   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```

2. **Instalar dependencias** (si partes desde cero):
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurar variables de entorno**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edita `.env` y sustituye `tu_clave_aqui` por tu clave real de Google AI Studio (`GEMINI_API_KEY`).

4. **Ejecutar la fase de ingestión**:
   ```bash
   python ingest.py
   ```
   Opcionalmente puedes ajustar el tamaño y solapamiento de los chunks:
   ```bash
   python ingest.py --chunk-size 600 --chunk-overlap 100
   ```

5. **Iniciar el CLI de consultas**:
   ```bash
   python main.py
   ```

### Preguntas de prueba sugeridas (sobre los documentos de ejemplo)
- *¿Qué días tengo que ir a la oficina y cuál es el bono para montar mi oficina en casa?*
- *¿Cuánto presupuesto anual de formación tengo y qué límite aprueba mi mánager directo?*
- *¿Cuál es la política de reembolso de gimnasio?* (debe indicar claramente que no está en los documentos).

---

## ¿Qué cambiaría para llevarlo a producción?

Un archivo `vector_store.json` en memoria con búsqueda lineal $O(N \cdot d)$ es ideal para prototipos y bases de conocimiento pequeñas (cientos o pocos miles de chunks). Para escalar a producción habría que introducir:

1. **Base de datos vectorial con índices ANN** (*Approximate Nearest Neighbors*): migrar de JSON plano a **PostgreSQL + `pgvector`** (índice HNSW/IVFFlat) o **Chroma / Qdrant** para consultas sub-10ms sobre millones de chunks y persistencia transaccional.
2. **Ingesta incremental y versionado**: calcular *hashes* SHA-256 por archivo para re-indexar únicamente documentos nuevos o modificados, con metadatos de fecha, departamento y permisos (ACL por usuario).
3. **Búsqueda híbrida + Re-ranking**: combinar similitud vectorial densa con búsqueda léxica **BM25** (útil para códigos, acrónimos y correos exactos) y aplicar un modelo *cross-encoder* de re-ranking antes de pasar el Top-K al LLM.
4. **Chunking consciente de estructura**: dividir por encabezados Markdown (`#`, `##`), tablas y límites de página PDF en lugar de solo longitud en caracteres.
5. **Observabilidad, caché y resiliencia**: reintentos con *backoff* exponencial ante límites de cuota (429), caché de embeddings/respuestas frecuentes y evaluación automática (*RAGAS* / *golden datasets*) para medir *faithfulness* y *context recall*.
