from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações do projeto RAG, carregadas de variáveis de ambiente ou .env.

    Comentários importantes:
    - O projeto é executável sem chaves (LLM_PROVIDER=dummy)
    - Para uso com OpenAI/Azure/Ollama, configure as chaves/endpoint
    """

    # Diretórios
    # Raiz do projeto (opcional)
    root_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_raw_dir: Path = Field(default=Path("data/raw"))
    index_dir: Path = Field(default=Path("data/index/faiss"))

    # Chunking e recuperação
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 5

    # Modelos
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM provider
    llm_provider: str = Field(default=os.getenv("LLM_PROVIDER", "dummy"))
    model_name: str = Field(default=os.getenv("MODEL_NAME", "gpt-4o-mini"))

    # OpenAI
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    # Azure OpenAI
    azure_openai_endpoint: str | None = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_openai_api_key: str | None = os.getenv("AZURE_OPENAI_API_KEY")
    azure_openai_deployment: str | None = os.getenv("AZURE_OPENAI_DEPLOYMENT")

    # Ollama
    ollama_base_url: str = Field(default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = Field(default=os.getenv("OLLAMA_MODEL", "llama3.1:8b"))

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
