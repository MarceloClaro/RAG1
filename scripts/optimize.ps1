Param(
    [switch]$Analyze,
    [switch]$Recompute,
    [int]$ChunkSize,
    [int]$Overlap
)
. .\.venv\Scripts\Activate.ps1

$args_list = @()
if ($Analyze) { $args_list += "--analyze" }
if ($Recompute) { $args_list += "--recompute" }
if ($ChunkSize) { $args_list += "--chunk-size"; $args_list += $ChunkSize }
if ($Overlap) { $args_list += "--overlap"; $args_list += $Overlap }

python .\scripts\optimize_entry.py @args_list
