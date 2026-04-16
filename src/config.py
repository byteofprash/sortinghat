"""
Configuration loader.

Reads from:
  1. Environment variables (highest priority)
  2. config/config.yaml for structured defaults
  3. .env file via python-dotenv

Usage:
    from src.config import get_settings, load_yaml_config
    settings = get_settings()
    cfg = load_yaml_config()
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv()

_REPO_ROOT = Path(__file__).parent.parent


def _expand_env_vars(obj: object) -> object:
    """Recursively expand ${ENV_VAR} placeholders in YAML values."""
    if isinstance(obj, str):
        return re.sub(
            r"\$\{([^}]+)\}",
            lambda m: os.environ.get(m.group(1), m.group(0)),
            obj,
        )
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(i) for i in obj]
    return obj


def load_yaml_config(path: str | None = None) -> dict:
    """Load and env-expand config/config.yaml (or a custom path)."""
    config_path = Path(path) if path else _REPO_ROOT / "config" / "config.yaml"
    with config_path.open() as f:
        raw = yaml.safe_load(f)
    return _expand_env_vars(raw)


class Settings(BaseSettings):
    """
    Flat settings object sourced from environment variables.
    Used by serving layer and scripts; KFP components receive
    values as explicit component parameters instead.
    """

    # GCP
    gcp_project_id: str
    gcp_region: str = "us-central1"
    gcp_bq_dataset: str = "sortinghat"
    gcp_bq_location: str = "US"
    gcp_vertex_bucket: str

    # Talon.one
    talone_base_url: str
    talone_api_key: str
    talone_app_id: int = 1

    # Pipeline
    pipeline_service_account: str = ""

    # Serving
    serving_top_n: int = Field(default=10, ge=1, le=100)
    serving_host: str = "0.0.0.0"
    serving_port: int = 8080

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
