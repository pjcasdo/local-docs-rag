"""Fase de ingestión para local-docs-rag.

Lee documentos (.txt, .md, .pdf) desde la carpeta `docs/`, divide el texto en
fragmentos (chunks) con solapamiento configurable, genera sus embeddings usando
el SDK oficial `google-genai` y persiste el índice en `vector_store.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def extract_text(file_path: Path) -> str:
    """Extrae texto plano de un archivo .txt, .md o .pdf."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(text.strip() for text in pages_text if text.strip())

    raise ValueError(f"Extensión no soportada: {file_path.suffix}")


def chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[str]:
    """Divide un texto en fragmentos de tamaño máximo `chunk_size` con solapamiento."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap debe estar entre 0 y chunk_size - 1.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Ajustar el corte hacia atrás a un separador natural para evitar cortar palabras.
        if end < text_length:
            search_floor = start + chunk_size // 2
            for separator in ("\n\n", "\n", ". ", " "):
                split_pos = cleaned.rfind(separator, search_floor, end)
                if split_pos != -1:
                    end = split_pos + len(separator)
                    break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else start + 1

    return chunks


def discover_documents(docs_dir: Path) -> list[Path]:
    """Devuelve todos los archivos soportados dentro de `docs_dir` ordenados por ruta."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        return []

    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def generate_embeddings(
    client: genai.Client,
    model: str,
    texts: list[str],
    batch_size: int = 50,
) -> list[list[float]]:
    """Genera embeddings en lotes usando `client.models.embed_content`."""
    all_vectors: list[list[float]] = []

    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        response = client.models.embed_content(
            model=model,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        if not response.embeddings or len(response.embeddings) != len(batch):
            raise RuntimeError(
                "La respuesta de embeddings no coincide con el tamaño del lote enviado."
            )
        for item in response.embeddings:
            if not item.values:
                raise RuntimeError("Se recibió un vector de embedding vacío.")
            all_vectors.append(list(item.values))

    return all_vectors


def build_vector_store(
    docs_dir: Path,
    output_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int,
) -> None:
    """Ejecuta el pipeline completo de lectura, chunking, embedding y guardado."""
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "tu_clave_aqui":
        print(
            "Error: Configura una GEMINI_API_KEY válida en tu archivo .env.",
            file=sys.stderr,
        )
        sys.exit(1)

    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    if not embedding_model:
        embedding_model = DEFAULT_EMBEDDING_MODEL

    documents = discover_documents(docs_dir)
    if not documents:
        print(
            f"No se encontraron documentos (.txt, .md, .pdf) en '{docs_dir}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    records: list[dict[str, Any]] = []
    for doc_path in documents:
        rel_source = doc_path.relative_to(docs_dir).as_posix()
        raw_text = extract_text(doc_path)
        chunks = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"[Ingesta] {rel_source}: {len(chunks)} chunks generados.")

        for idx, chunk in enumerate(chunks):
            records.append(
                {
                    "source": rel_source,
                    "chunk_id": idx,
                    "text": chunk,
                }
            )

    if not records:
        print("Error: Los documentos no contienen texto extraíble.", file=sys.stderr)
        sys.exit(1)

    print(
        f"\nGenerando embeddings para {len(records)} chunks "
        f"con el modelo '{embedding_model}'..."
    )
    client = genai.Client(api_key=api_key)
    vectors = generate_embeddings(
        client=client,
        model=embedding_model,
        texts=[record["text"] for record in records],
        batch_size=batch_size,
    )

    for record, vector in zip(records, vectors):
        record["embedding"] = vector

    payload = {
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_chunks": len(records),
        "chunks": records,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Vector store guardado correctamente en '{output_path}'.")


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos para la ingestión."""
    parser = argparse.ArgumentParser(
        description="Ingesta documentos locales y genera vector_store.json con Gemini."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("docs"),
        help="Carpeta con los documentos de entrada (por defecto: docs).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("vector_store.json"),
        help="Ruta del archivo JSON de salida (por defecto: vector_store.json).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=600,
        help="Tamaño máximo de cada chunk en caracteres (por defecto: 600).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="Solapamiento entre chunks en caracteres (por defecto: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Número de chunks por llamada a la API de embeddings (por defecto: 50).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_vector_store(
        docs_dir=args.docs_dir,
        output_path=args.output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
    )
