# RAG Qualis A1 (Windows-first)

Sistema Retrieval-Augmented Generation (RAG) com rigor metodológico, projetado para execução local em Windows/PowerShell e integração opcional a provedores (OpenAI/Azure/Ollama).

 
## Objetivos

- Ingestão de documentos (PDF, TXT, MD), chunking e indexação vetorial (FAISS)
- Recuperação + Geração com rastreabilidade (docs citados, latência, custo estimado)
- Avaliação com RAGAS (quando disponível) e métricas locais de fallback
- Protocolo experimental (Qualis A1): métricas, ablações e reprodutibilidade

 
## Estrutura

- `src/rag_qualis`: código-fonte (config, ingest, retriever, pipeline, eval, utils)
- `data/`: `raw/` documentos brutos, `index/` índices, `eval/` datasets de avaliação
- `scripts/`: automações PowerShell para Windows (setup, ingest, query, eval, test, lint)
- `tests/`: testes unitários (executam offline com LLM dummy)
- `docs/`: metodologia e protocolo experimental

 
## Requisitos

- Windows com PowerShell 5.1+ (ou PowerShell 7)
- Python 3.10+

 
## Como começar

1. Configurar venv e instalar dependências

```powershell
# Windows PowerShell
py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -U pip; pip install -e .
# (opcionais)
# pip install -e .[eval]
# pip install -e .[ollama]
# pip install -e .[azure]
```

 
 
1. Adicionar dados e indexar

```powershell
# Coloque seus PDFs/TXT/MD em data/raw
./scripts/ingest.ps1
```

 
 
1. Perguntar

```powershell
./scripts/query.ps1 -Question "O que está no corpus?"
```

 
 
1. Avaliar (exemplo)

```powershell
./scripts/eval.ps1
```

## Variáveis de ambiente (.env)

Copie `.env.example` para `.env` e ajuste conforme necessário.

- OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT
- LLM_PROVIDER: openai | azure | ollama | dummy
- EMBEDDING_MODEL: sentence-transformers/all-MiniLM-L6-v2
- INDEX_DIR: data/index/faiss

## Metodologia (Qualis A1)

Ver `docs/methodology.md` para: desenho experimental, métricas (faithfulness, relevância, precisão/recall de contexto), custo e latência, ablações (k, chunk size/overlap, rerank on/off), checklist de reprodutibilidade.

## Testes e Qualidade

```powershell
./scripts/test.ps1
./scripts/lint.ps1
./scripts/format.ps1
```

 
## Licença

MIT
