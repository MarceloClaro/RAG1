"""
Script para analisar feedback e recalcular chunks/embeddings.
"""

import argparse
from pathlib import Path

from rich import print
from rich.prompt import Confirm, IntPrompt

from rag_qualis.feedback import FeedbackManager, recompute_chunks_and_embeddings


def main():
    parser = argparse.ArgumentParser(description="Análise de feedback e otimização")
    parser.add_argument("--analyze", action="store_true", help="Analisar feedback coletado")
    parser.add_argument("--recompute", action="store_true", help="Recalcular chunks e embeddings")
    parser.add_argument("--chunk-size", type=int, help="Novo tamanho de chunk")
    parser.add_argument("--overlap", type=int, help="Novo overlap entre chunks")
    args = parser.parse_args()

    feedback_mgr = FeedbackManager()

    if args.analyze or not args.recompute:
        print("[cyan]📊 Análise de Feedback[/cyan]\n")
        stats = feedback_mgr.analyze_feedback()
        
        if stats["total"] == 0:
            print("[yellow]Nenhum feedback coletado ainda.[/yellow]")
        else:
            print(f"[bold]Total de avaliações:[/bold] {stats['total']}")
            print(f"[bold]Média de avaliação:[/bold] {stats['avg_rating']}/5")
            print(f"[bold]Avaliações baixas (≤2):[/bold] {stats['low_ratings']}")
            
            if stats["recommendations"]:
                print("\n[yellow]💡 Recomendações:[/yellow]")
                for rec in stats["recommendations"]:
                    print(f"  • {rec}")

    if args.recompute:
        print("\n[cyan]🔄 Recalculando Chunks e Embeddings[/cyan]\n")
        
        chunk_size = args.chunk_size
        overlap = args.overlap
        
        if not chunk_size:
            chunk_size = IntPrompt.ask("Novo tamanho de chunk", default=800)
        if not overlap:
            overlap = IntPrompt.ask("Novo overlap", default=100)
        
        if not Confirm.ask(f"Confirma recalcular com chunk_size={chunk_size}, overlap={overlap}?"):
            print("[yellow]Operação cancelada.[/yellow]")
            return

        try:
            num_chunks, dim = recompute_chunks_and_embeddings(
                source_dir=Path("data/raw"),
                index_dir=Path("data/index/faiss"),
                new_chunk_size=chunk_size,
                new_overlap=overlap,
            )
            print(f"\n[green]✓ Sucesso! {num_chunks} chunks criados, dimensão {dim}[/green]")
            print("[yellow]⚠️  Lembre-se de testar novamente com queries de exemplo![/yellow]")
        except Exception as e:
            print(f"[red]Erro ao recalcular: {e}[/red]")


if __name__ == "__main__":
    main()
