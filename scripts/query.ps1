Param(
    [Parameter(Mandatory = $true)][string]$Question,
    [int]$TopK = 5
)
. .\.venv\Scripts\Activate.ps1
python .\scripts\query_entry.py --question "$Question" --top-k $TopK