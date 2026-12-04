"""Central settings. Every value can be overridden in .env (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LEVELS = ("simple", "moderate", "hard")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_price: float  # USD per 1M input tokens (estimate; verify on the provider's pricing page)
    output_price: float  # USD per 1M output tokens

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000


def _model(prefix: str, name: str, price_in: float, price_out: float) -> ModelSpec:
    return ModelSpec(
        name=os.getenv(f"{prefix}_MODEL", name),
        input_price=float(os.getenv(f"{prefix}_PRICE_IN", price_in)),
        output_price=float(os.getenv(f"{prefix}_PRICE_OUT", price_out)),
    )


@dataclass(frozen=True)
class Settings:
    small: ModelSpec
    medium: ModelSpec
    large: ModelSpec
    confidence_threshold: float = 0.7  # below this, escalate to the next level
    retrieval_threshold: float = 0.35  # cosine similarity that counts as "about our documents"
    max_cost_per_request: float = 0.01  # USD; stop escalating once spent
    max_tokens: int = 512
    docs_dir: Path = ROOT / "data" / "docs"
    chroma_dir: Path = ROOT / ".chroma"
    log_db: Path = ROOT / "logs" / "neuroroute.db"

    def verifier_for(self, level: str) -> ModelSpec:
        """Which model checks the answer produced at each level."""
        return {"simple": self.small, "moderate": self.medium, "hard": self.medium}[level]


def load_settings() -> Settings:
    return Settings(
        small=_model("NR_SMALL", "llama-3.1-8b-instant", 0.05, 0.08),
        medium=_model("NR_MEDIUM", "meta-llama/llama-4-scout-17b-16e-instruct", 0.11, 0.34),
        large=_model("NR_LARGE", "llama-3.3-70b-versatile", 0.59, 0.79),
        confidence_threshold=float(os.getenv("NR_CONFIDENCE_THRESHOLD", 0.7)),
        retrieval_threshold=float(os.getenv("NR_RETRIEVAL_THRESHOLD", 0.35)),
        max_cost_per_request=float(os.getenv("NR_MAX_COST", 0.01)),
    )
