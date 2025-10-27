# Metodologia Experimental (Qualis A1)

Este documento descreve o protocolo metodológico para experimentos com o sistema RAG deste repositório.

 
## 1. Objetivo e Hipóteses

- Objetivo: avaliar a qualidade de respostas geradas por RAG no domínio-alvo com foco em fidelidade factual e relevância contextual.
- Hipóteses:
  - H1: Aumentar TOP_K melhora relevância até um platô, com custo/latência crescentes.
  - H2: Chunk sizes maiores reduzem recall de contexto; overlaps moderados melhoram coerência.
  - H3: Reranking (quando habilitado) melhora precisão do contexto, com custo adicional.

 
## 2. Dados

- Fonte: `data/raw/` (PDF/TXT/MD). Manter registro de origem e data.
- Pré-processamento: normalização de whitespace, chunking com overlap.
- Versões: versionar corpus (commit SHA) e parâmetros do índice no artefato `data/index/faiss/config.json`.

 
## 3. Configuração Experimental

- Ambiente: Windows + Python 3.10+, versões de libs pinadas em `pyproject.toml`.
- Variáveis de ambiente: `.env` (provider LLM, chaves, modelos).
- Parâmetros RAG: `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL`.

 
## 4. Métricas

- Qualidade (automáticas):
  - Faithfulness (RAGAS)
  - Answer Relevancy (RAGAS)
  - Context Precision/Recall (RAGAS)
- Fallback local (quando RAGAS indisponível):
  - Overlap lexical entre resposta e contextos (proxy simples)
  - Densidade de citações (proporção de trechos citados)
- Eficiência:
  - Latência total (ms) e por etapa (retrieval, geração)
  - Custo estimado (tokens × preço do provider, quando aplicável)

 
## 5. Procedimento

1. Ingestão e indexação: `scripts/ingest.ps1` (gera índice FAISS e metadados)
2. Execução de queries: `scripts/query.ps1` (salva trace em `runs/` opcional)
3. Avaliação:
   - Com RAGAS: `scripts/eval.ps1` usando dataset CSV em `data/eval/`
   - Fallback: `rag_qualis.eval.run_local_eval`

 
## 6. Ablações

- TOP_K ∈ {3, 5, 10}
- CHUNK_SIZE ∈ {400, 800, 1200}
- CHUNK_OVERLAP ∈ {50, 100, 200}
- Rerank ∈ {off, on (placeholder)}

Registrar resultados (CSV/JSON) com: parâmetros, métricas, latência, custo, data/hora e hash do índice.

 
## 7. Ameaças à Validade

- Overfitting ao conjunto de perguntas
- Dependência do provider LLM (variação intra-dia)
- PDFs com OCR imperfeito

 
## 8. Reprodutibilidade

- Scripts para preparação/execução/avaliação
- Fixar seeds (quando aplicável) e versões
- Armazenar resultados e configuração experimental junto com hash do commit

 
## 9. Ética e Segurança

- Remover PII sensível nos dados
- Guardrails (não implementados por padrão) podem ser integrados antes da geração

 
## 10. Relato

- Tabelas com métricas medianas e IC 95%
- Gráficos de trade-off (qualidade vs. latência/custo)
- Discussão e limitações
