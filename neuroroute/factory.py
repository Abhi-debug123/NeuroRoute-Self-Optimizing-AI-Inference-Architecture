"""Builds the real components (Groq + ChromaDB) used by the CLI, evaluation and dashboard."""
from __future__ import annotations

from .config import Settings, load_settings
from .llm import GroqClient
from .retriever import Retriever
from .router import NeuroRouter


def build(settings: Settings | None = None):
    settings = settings or load_settings()
    llm = GroqClient()
    retriever = Retriever(settings.docs_dir, settings.chroma_dir)
    return settings, llm, retriever, NeuroRouter(llm, retriever, settings)
