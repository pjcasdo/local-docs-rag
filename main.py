"""Fase de consulta interactiva CLI para local-docs-rag.

Carga `vector_store.json`, calcula la similitud del coseno usando exclusivamente
la librería estándar `math` y consulta a Google Gemini con una instrucción de
sistema estricta basada únicamente en los fragmentos recuperados.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_TOP_K = 3

SYSTEM_INSTRUCTION = """Eres un asistente documental estricto. Tu única fuente de verdad son los fragmentos de contexto proporcionados en el mensaje del usuario.

Reglas obligatorias:
1. Responde EXCLUSIVAMENTE utilizando la información explícita en los fragmentos recuperados. No uses conocimiento previo ni completes datos faltantes.
2. Cita siempre el archivo de origen exacto (por ejemplo: [Fuente: politica_remoto.md]) junto a cada dato o afirmación que proporciones.
3. Si la respuesta no aparece en los fragmentos recuperados o la información es insuficiente para responder con certeza, dilo claramente con una frase como: "No he encontrado esa información en los documentos disponibles."
4. Si solo puedes responder una parte de la pregunta, indica qué parte está cubierta (citando la fuente) y aclara qué parte no figura en los documentos.
5. Responde en español de forma clara, precisa y concisa."""


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcula la similitud del coseno entre dos vectores usando `math`."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0

    dot_product = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def load_vector_store(store_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Carga los chunks y metadatos desde `vector_store.json`."""
    if not store_path.exists():
        raise FileNotFoundError(
            f"No existe '{store_path}'. Ejecuta primero 'python ingest.py'."
        )

    raw_data = json.loads(store_path.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict):
        chunks = raw_data.get("chunks", [])
        stored_model = raw_data.get("embedding_model")
    elif isinstance(raw_data, list):
        chunks = raw_data
        stored_model = None
    else:
        raise ValueError("Formato inválido en vector_store.json.")

    if not chunks:
        raise ValueError(
            f"'{store_path}' no contiene chunks. Vuelve a ejecutar 'python ingest.py'."
        )

    return chunks, stored_model


def retrieve_top_k(
    query_vector: list[float],
    chunks: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[float, dict[str, Any]]]:
    """Ordena los chunks por similitud del coseno descendente y devuelve el Top-K."""
    scored = [
        (cosine_similarity(query_vector, chunk["embedding"]), chunk)
        for chunk in chunks
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def format_context(retrieved: list[tuple[float, dict[str, Any]]]) -> str:
    """Formatea los fragmentos recuperados para inyectarlos en el prompt."""
    sections = []
    for rank, (score, chunk) in enumerate(retrieved, start=1):
        header = (
            f"[Fragmento {rank} | Fuente: {chunk['source']} | "
            f"Chunk: {chunk['chunk_id']} | Similitud: {score:.4f}]"
        )
        sections.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(sections)


def print_usage_metadata(usage: types.GenerateContentResponseUsageMetadata | None) -> None:
    """Muestra el consumo de tokens reportado por Gemini."""
    print("\n--- Consumo de tokens (usage_metadata) ---")
    if usage is None:
        print("No disponible en la respuesta.")
        return

    print(f"Prompt tokens:     {usage.prompt_token_count or 0}")
    print(f"Respuesta tokens:  {usage.candidates_token_count or 0}")
    if usage.thoughts_token_count:
        print(f"Razonamiento:      {usage.thoughts_token_count}")
    print(f"Total tokens:      {usage.total_token_count or 0}")


def answer_question(
    client: genai.Client,
    question: str,
    chunks: list[dict[str, Any]],
    gemini_model: str,
    embedding_model: str,
    top_k: int,
) -> None:
    """Ejecuta el flujo RAG completo para una pregunta de usuario."""
    embed_response = client.models.embed_content(
        model=embedding_model,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    if not embed_response.embeddings or not embed_response.embeddings[0].values:
        raise RuntimeError("No se pudo generar el embedding de la pregunta.")

    query_vector = list(embed_response.embeddings[0].values)
    top_chunks = retrieve_top_k(query_vector, chunks, top_k=top_k)
    context_block = format_context(top_chunks)

    prompt = (
        f"Contexto recuperado:\n\n{context_block}\n\n"
        f"Pregunta del usuario:\n{question}"
    )

    gen_response = client.models.generate_content(
        model=gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )

    answer_text = (gen_response.text or "").strip()
    print("\n=== Respuesta ===")
    print(answer_text if answer_text else "(Sin texto en la respuesta)")

    print(f"\n--- Fuentes recuperadas (Top-{len(top_chunks)}) ---")
    for rank, (score, chunk) in enumerate(top_chunks, start=1):
        print(
            f"{rank}. {chunk['source']} (chunk #{chunk['chunk_id']}) "
            f"— similitud: {score:.4f}"
        )

    print_usage_metadata(gen_response.usage_metadata)


def run_cli(store_path: Path, top_k: int) -> None:
    """Inicia el bucle interactivo de preguntas y respuestas en terminal."""
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "tu_clave_aqui":
        print(
            "Error: Configura una GEMINI_API_KEY válida en tu archivo .env.",
            file=sys.stderr,
        )
        sys.exit(1)

    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    embedding_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )

    try:
        chunks, stored_embedding_model = load_vector_store(store_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error cargando el índice: {exc}", file=sys.stderr)
        sys.exit(1)

    if stored_embedding_model and stored_embedding_model != embedding_model:
        print(
            f"Aviso: el índice se generó con '{stored_embedding_model}', pero "
            f"GEMINI_EMBEDDING_MODEL es '{embedding_model}'. Considera re-ejecutar ingest.py.",
            file=sys.stderr,
        )

    client = genai.Client(api_key=api_key)

    print("=" * 60)
    print("local-docs-rag | Asistente documental local con Gemini")
    print(f"Modelo LLM: {gemini_model} | Embeddings: {embedding_model}")
    print(f"Chunks indexados: {len(chunks)} | Top-K: {top_k}")
    print("Escribe 'salir' o 'exit' para terminar.")
    print("=" * 60)

    while True:
        try:
            question = input("\nPregunta > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break

        if not question:
            continue
        if question.lower() in {"salir", "exit", "quit"}:
            print("Hasta pronto.")
            break

        try:
            answer_question(
                client=client,
                question=question,
                chunks=chunks,
                gemini_model=gemini_model,
                embedding_model=embedding_model,
                top_k=top_k,
            )
        except Exception as exc:
            print(f"\nError al procesar la consulta: {exc}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos para la consulta."""
    parser = argparse.ArgumentParser(
        description="CLI de consulta RAG local sobre vector_store.json usando Gemini."
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=Path("vector_store.json"),
        help="Ruta al archivo vector_store.json (por defecto: vector_store.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Número de fragmentos a recuperar por consulta (por defecto: 3).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(store_path=args.store, top_k=args.top_k)
