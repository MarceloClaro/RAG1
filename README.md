# RAG Qualis A1 - Sistema Avançado com Memória, Feedback e Auditoria

Sistema Retrieval-Augmented Generation (RAG) com rigor metodológico Qualis A1, incluindo **histórico de conversação**, **feedback inteligente**, **otimização dinâmica** e **auditoria completa de chunks** para transparência e reprodutibilidade.

Projetado para execução local em Windows/PowerShell com integração a Ollama, OpenAI e Azure OpenAI.

## ✨ Funcionalidades Principais

### 🧠 RAG Core

- **Ingestão multinível**: suporte a PDF, TXT, MD com parsing inteligente
- **Chunking configurável**: tamanho e overlap ajustáveis (padrão: 800/100)
- **Embeddings semânticos**: sentence-transformers (all-MiniLM-L6-v2)
- **Indexação vetorial FAISS**: busca por similaridade com Inner Product
- **Recuperação Top-K**: retorna os K trechos mais relevantes
- **Geração com contexto**: LLM recebe chunks como prompt augmentation
- **Citações rastreáveis**: cada resposta inclui fontes com scores de similaridade

### 🔍 Auditoria Qualis A1 (NOVO! 🏆)

- **Transparência total**: exposição de todos os chunks utilizados no raciocínio
- **Metadados detalhados**: chunk_id, file_path, similarity_score, text_content, chunk_length
- **Contexto de raciocínio**: visualização formatada de todos os trechos fornecidos à LLM
- **Reprodutibilidade**: dados estruturados permitem replicação exata da resposta
- **Conformidade metodológica**: atende requisitos de auditoria científica

### 💬 Chat Inteligente

- **Histórico persistente** de conversação (memória entre sessões)
- **Respostas 100% em português brasileiro (pt-BR)**: prompt otimizado para coerência linguística
- **Contexto conversacional**: últimas 5 interações incluídas no prompt
- **Persistência em JSONL**: `data/chat_history.jsonl` com timestamps e metadados
- **Comandos especiais**: `/clear` para limpar histórico, `/stats` para estatísticas

### 📊 Feedback e Otimização

- **Sistema de avaliação**: 1-5 estrelas + comentários opcionais
- **Análise automática**: estatísticas agregadas com recomendações inteligentes
- **Alertas de qualidade**: notificação quando rating médio < 3.0 ou >30% avaliações baixas
- **Recálculo dinâmico**: reindexação com novos parâmetros baseada em feedback
- **Persistência**: `data/feedback.jsonl` com histórico completo de avaliações

### 📈 Metodologia Qualis A1

- **Avaliação RAGAS**: métricas de faithfulness, relevância, precisão/recall de contexto
- **Fallback local**: métricas lexicais quando RAGAS indisponível
- **Protocolo experimental**: ablações (k, chunk_size/overlap, rerank), reprodutibilidade
- **Rastreamento de performance**: latência, custos, throughput
- **Documentação rigorosa**: `docs/methodology.md` com desenho experimental completo

 
## 📦 Estrutura do Projeto

```text
RAG1/
├── .venv/                      # Ambiente virtual Python
├── .vscode/                    # Configurações VS Code
│   ├── launch.json            # Debug configurations
│   └── settings.json          # Workspace settings
├── data/
│   ├── raw/                   # Documentos fonte (.txt, .md, .pdf)
│   │   ├── sample.md
│   │   └── definicao_rag.md
│   ├── index/                 # Índices vetoriais FAISS
│   │   └── faiss/
│   │       ├── index.faiss    # Índice binário
│   │       ├── meta.jsonl     # Metadados dos chunks
│   │       └── config.json    # Configuração da indexação
│   ├── eval/                  # Datasets de avaliação
│   │   └── sample_eval.csv
│   ├── chat_history.jsonl     # Histórico de conversações
│   └── feedback.jsonl         # Feedback de usuários
├── docs/
│   └── methodology.md         # Protocolo Qualis A1
├── scripts/                   # Automações PowerShell
│   ├── setup.ps1             # Configuração inicial
│   ├── ingest.ps1            # Indexação de documentos
│   ├── query.ps1             # Query única
│   ├── chat.ps1              # Chat interativo
│   ├── optimize.ps1          # Análise/otimização
│   ├── eval.ps1              # Avaliação de qualidade
│   ├── test.ps1              # Testes unitários
│   ├── lint.ps1              # Verificação de código
│   ├── format.ps1            # Formatação automática
│   ├── ingest_entry.py       # Entry point para ingestão
│   ├── query_entry.py        # Entry point para query
│   ├── chat_entry.py         # Entry point para chat
│   ├── eval_entry.py         # Entry point para avaliação
│   └── optimize_entry.py     # Entry point para otimização
├── src/
│   └── rag_qualis/           # Código-fonte principal
│       ├── __init__.py
│       ├── config.py         # Configurações (Pydantic)
│       ├── utils.py          # Utilitários gerais
│       ├── ingest.py         # Pipeline de ingestão
│       ├── retriever.py      # Busca vetorial (FAISS)
│       ├── pipeline.py       # Orquestração RAG + LLMs
│       ├── eval.py           # Avaliação e métricas
│       └── feedback.py       # Sistema de feedback
├── tests/                    # Testes unitários (pytest)
│   ├── conftest.py
│   ├── test_retriever.py
│   └── test_pipeline.py
├── .env                      # Variáveis de ambiente (criar a partir de .env.example)
├── .gitignore
├── pyproject.toml            # Dependências e configuração do projeto
├── CHANGELOG.md              # Histórico de mudanças
└── README.md                 # Este arquivo
```

## 🛠️ Tecnologias e Dependências

### Core

- **Python 3.11+**: linguagem principal
- **Pydantic v2**: validação de configurações e tipos
- **python-dotenv**: gerenciamento de variáveis de ambiente
- **rich**: formatação de terminal e visualizações

### RAG Stack

- **sentence-transformers**: geração de embeddings (all-MiniLM-L6-v2)
- **faiss-cpu**: indexação e busca vetorial (Inner Product)
- **pypdf**: parsing de arquivos PDF
- **numpy**: operações vetoriais
- **tiktoken**: contagem de tokens (OpenAI)

### LLM Providers

- **openai SDK**: OpenAI e Azure OpenAI
- **ollama SDK** (opcional): integração com Ollama local
- Suporte a fallback HTTP para Ollama

### Avaliação

- **ragas** (opcional): métricas avançadas (faithfulness, relevancy, precision, recall)
- **pandas**: manipulação de datasets
- Métricas locais de fallback (lexical overlap, citation coverage)

### Desenvolvimento

- **pytest**: testes unitários
- **ruff**: linting (equivalente Flake8 + isort + mais)
- **black**: formatação de código

## 🔧 Parâmetros e Configuração Avançada

### Variáveis de ambiente (.env)

```env
# === PROVIDER LLM ===
LLM_PROVIDER=ollama              # openai | azure | ollama | dummy
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=deepseek-r1:14b

# === EMBEDDINGS ===
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# === INDEXAÇÃO ===
INDEX_DIR=data/index/faiss
CHUNK_SIZE=800                   # Tamanho do chunk (caracteres)
CHUNK_OVERLAP=100                # Overlap entre chunks adjacentes
TOP_K=5                          # Número de chunks recuperados

# === OPENAI (opcional) ===
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4

# === AZURE OPENAI (opcional) ===
AZURE_OPENAI_ENDPOINT=https://....openai.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

### Ajuste de parâmetros

#### CHUNK_SIZE e CHUNK_OVERLAP

- **CHUNK_SIZE**: tamanho médio dos trechos
  - Pequeno (400-600): mais granular, melhor para respostas específicas
  - Médio (600-1000): balanceado (padrão: 800)
  - Grande (1000-1500): mais contexto, pode diluir relevância

- **CHUNK_OVERLAP**: sobreposição entre chunks adjacentes
  - Baixo (50-100): menos redundância, índice menor
  - Médio (100-200): balanceado (padrão: 100)
  - Alto (200-300): melhor para tópicos contínuos, índice maior

#### TOP_K

- **TOP_K**: número de chunks recuperados
  - Baixo (2-3): mais rápido, menos contexto
  - Médio (5-7): balanceado (padrão: 5)
  - Alto (10-15): mais cobertura, pode gerar ruído

**Recomendações por caso de uso**:

| Caso de uso | CHUNK_SIZE | OVERLAP | TOP_K |
|-------------|-----------|---------|-------|
| FAQ/Q&A curtas | 400 | 50 | 3 |
| Documentação técnica | 800 | 100 | 5 |
| Artigos científicos | 1000 | 150 | 7 |
| Livros/textos longos | 1200 | 200 | 10 |

## 🏆 Auditoria Qualis A1 - Detalhes Técnicos

### Por que auditoria?

A auditoria de chunks é essencial para:

1. **Transparência**: qualquer pessoa pode verificar quais trechos foram usados
2. **Reprodutibilidade**: permite replicar exatamente a mesma resposta
3. **Verificabilidade**: facilita identificar erros ou vieses
4. **Conformidade**: atende requisitos de metodologia científica Qualis A1
5. **Debugging**: identifica problemas no chunking ou retrieval

### Estrutura dos dados de auditoria

Cada resposta inclui:

```python
Answer(
    text="...",                  # Resposta gerada
    citations=[...],             # Lista de RetrievedDoc
    prompt="...",               # Prompt completo enviado à LLM
    latency_ms=1234.5,          # Latência da geração
    provider="ollama",          # Provider usado
    reasoning_context="...",    # String formatada com todos os chunks
    chunks_used=[              # Lista de dicionários com metadados
        {
            "chunk_id": 1,
            "file_path": "data/raw/doc.md",
            "similarity_score": 0.657,
            "text_content": "...",
            "chunk_length": 800,
            "used_in_context": True
        },
        ...
    ]
)
```

---
