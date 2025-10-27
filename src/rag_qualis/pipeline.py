from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rich import print

from .config import settings
from .retriever import RetrievedDoc, Retriever


@dataclass
class Answer:
    text: str
    citations: list[RetrievedDoc]
    prompt: str
    latency_ms: float
    provider: str


@dataclass
class ChatMessage:
    role: str  # "user" ou "assistant"
    content: str
    timestamp: str
    citations: list[RetrievedDoc] | None = None


class BaseLLM:
    def generate(self, system: str, user: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class DummyLLM(BaseLLM):
    def generate(self, system: str, user: str) -> str:
        # Gera uma resposta simples que ecoa a pergunta e insere placeholder de citações
        return f"[DUMMY] {user}\n\n(Consulte as citações fornecidas acima para detalhes.)"


class OpenAILLM(BaseLLM):  # pragma: no cover - requer chave
    def __init__(self, model: str, api_key: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


class AzureOpenAILLM(BaseLLM):  # pragma: no cover - requer chave
    def __init__(self, endpoint: str, api_key: str, deployment: str):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            azure_endpoint=endpoint, api_key=api_key, api_version="2024-06-01"
        )
        self.deployment = deployment

    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


class OllamaLLM(BaseLLM):  # pragma: no cover - requer serviço local
    def __init__(self, base_url: str, model: str):
        try:
            import ollama
        except Exception:  # fallback simples via HTTP
            import requests

            self._requests = requests
            self.base_url = base_url.rstrip("/")
            self.model = model
            self._use_http = True
        else:
            self.client = ollama
            self.base_url = base_url
            self.model = model
            self._use_http = False

    def generate(self, system: str, user: str) -> str:
        if getattr(self, "_use_http", False):
            r = self._requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": f"{system}\n\n{user}", "stream": False},
                timeout=600,
            )
            r.raise_for_status()
            data = r.json()
            return data.get("response", "")
        else:
            out = self.client.generate(model=self.model, prompt=f"{system}\n\n{user}")
            return out.get("response", "")


def build_llm() -> BaseLLM:
    prov = settings.llm_provider.lower()
    if prov == "openai" and settings.openai_api_key:
        return OpenAILLM(model=settings.model_name, api_key=settings.openai_api_key)
    if (
        prov == "azure"
        and settings.azure_openai_endpoint
        and settings.azure_openai_api_key
        and settings.azure_openai_deployment
    ):
        return AzureOpenAILLM(
            endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            deployment=settings.azure_openai_deployment,
        )
    if prov == "ollama":
        return OllamaLLM(base_url=settings.ollama_base_url, model=settings.ollama_model)
    return DummyLLM()


def format_prompt(
    question: str, contexts: list[RetrievedDoc], history: list[ChatMessage] | None = None
) -> tuple[str, str]:
    system = (
        "Você é um assistente especializado que responde EXCLUSIVAMENTE em português brasileiro (pt-BR). "
        "Responda com base nos trechos de contexto fornecidos. "
        "Inclua citações numeradas [1], [2], etc. "
        "Se a informação não estiver no contexto, informe claramente. "
        "IMPORTANTE: Sua resposta DEVE estar 100% em português brasileiro, sem misturar inglês ou outros idiomas."
    )

    # Adicionar histórico de conversa ao contexto
    history_text = ""
    if history:
        history_text = "\n\n=== HISTÓRICO DA CONVERSA ===\n"
        for msg in history[-5:]:  # Últimas 5 interações
            role_label = "Usuário" if msg.role == "user" else "Assistente"
            history_text += f"{role_label}: {msg.content}\n"
        history_text += "=== FIM DO HISTÓRICO ===\n"

    ctx_lines = []
    for i, d in enumerate(contexts, start=1):
        ctx_lines.append(f"[{i}] ({d.path})\n{d.text}")

    user = (
        history_text
        + "Contexto:\n"
        + "\n\n".join(ctx_lines)
        + "\n\n"
        + f"Pergunta: {question}\n\nResponda SEMPRE em português brasileiro (pt-BR)."
    )
    return system, user


class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None, llm: BaseLLM | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or build_llm()
        self.history: list[ChatMessage] = []
        self.history_file = Path("data/chat_history.jsonl")
        self._load_history()

    def _load_history(self):
        """Carrega histórico de conversa do arquivo."""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    for line in f:
                        data = json.loads(line)
                        self.history.append(
                            ChatMessage(
                                role=data["role"],
                                content=data["content"],
                                timestamp=data["timestamp"],
                                citations=None,  # Não recarregar citações
                            )
                        )
            except Exception as e:
                print(f"[yellow]Aviso: erro ao carregar histórico: {e}[/yellow]")

    def _save_message(self, msg: ChatMessage):
        """Salva mensagem no histórico."""
        self.history.append(msg)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_file, "a", encoding="utf-8") as f:
            data = {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
            }
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

    def clear_history(self):
        """Limpa histórico de conversa."""
        self.history = []
        if self.history_file.exists():
            self.history_file.unlink()
        print("[green]Histórico limpo com sucesso![/green]")

    def query(self, question: str, top_k: int | None = None) -> Answer:
        t0 = time.perf_counter()

        # Salvar pergunta do usuário
        user_msg = ChatMessage(role="user", content=question, timestamp=datetime.now().isoformat())
        self._save_message(user_msg)

        # Recuperar documentos
        docs = self.retriever.search(question, k=top_k or settings.top_k)

        # Gerar resposta com histórico
        system, user = format_prompt(
            question, docs, history=self.history[:-1]
        )  # Excluir última msg (atual)
        ans = self.llm.generate(system, user)

        dt = (time.perf_counter() - t0) * 1000

        # Salvar resposta do assistente
        assistant_msg = ChatMessage(
            role="assistant",
            content=ans,
            timestamp=datetime.now().isoformat(),
            citations=docs,
        )
        self._save_message(assistant_msg)

        print(f"[dim]Latência total: {dt:.1f} ms[/dim]")
        return Answer(
            text=ans,
            citations=docs,
            prompt=system + "\n\n" + user,
            latency_ms=dt,
            provider=settings.llm_provider,
        )
