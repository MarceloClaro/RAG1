"""
Script interativo de conversação com histórico e feedback.
"""

import argparse

from rich import print
from rich.prompt import Confirm, IntPrompt, Prompt

from rag_qualis.feedback import FeedbackEntry, FeedbackManager
from rag_qualis.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Chat interativo com RAG")
    parser.add_argument("--clear-history", action="store_true", help="Limpar histórico antes de começar")
    parser.add_argument("--top-k", type=int, default=5, help="Número de documentos a recuperar")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    feedback_mgr = FeedbackManager()

    if args.clear_history and Confirm.ask("Deseja limpar o histórico de conversa?"):
        pipeline.clear_history()

    print("[bold cyan]🤖 Chat RAG Interativo - Digite 'sair' para encerrar[/bold cyan]")
    print(f"[dim]Histórico: {len(pipeline.history)} mensagens carregadas[/dim]\n")

    while True:
        try:
            question = Prompt.ask("[bold green]Você[/bold green]")
            
            if question.lower() in ["sair", "exit", "quit"]:
                print("[yellow]Encerrando chat...[/yellow]")
                break

            if not question.strip():
                continue

            # Executar query
            answer = pipeline.query(question, top_k=args.top_k)

            # Exibir resposta
            print(f"\n[bold blue]Assistente[/bold blue]: {answer.text}\n")
            
            # Mostrar citações
            if answer.citations:
                print("[dim]📚 Fontes:[/dim]")
                for i, doc in enumerate(answer.citations, 1):
                    print(f"[dim]  [{i}] {doc.path} (score={doc.score:.3f})[/dim]")
            print()

            # Coletar feedback opcional
            if Confirm.ask("Deseja avaliar esta resposta?", default=False):
                rating = IntPrompt.ask("Avaliação (1-5)", default=3)
                comment = Prompt.ask("Comentário (opcional)", default="")
                
                feedback = FeedbackEntry(
                    question=question,
                    answer=answer.text,
                    rating=rating,
                    comment=comment if comment else None,
                    retrieved_docs=[d.path for d in answer.citations],
                )
                feedback_mgr.save_feedback(feedback)

        except KeyboardInterrupt:
            print("\n[yellow]Encerrando chat...[/yellow]")
            break
        except Exception as e:
            print(f"[red]Erro: {e}[/red]")

    # Mostrar estatísticas finais
    print(f"\n[cyan]Total de mensagens nesta sessão: {len(pipeline.history)}[/cyan]")
    
    stats = feedback_mgr.analyze_feedback()
    if stats["total"] > 0:
        print(f"[cyan]Feedback coletado: {stats['total']} avaliações, média {stats['avg_rating']}/5[/cyan]")


if __name__ == "__main__":
    main()
