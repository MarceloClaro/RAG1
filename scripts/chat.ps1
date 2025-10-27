Param(
    [switch]$ClearHistory
)
. .\.venv\Scripts\Activate.ps1

$args_list = @()
if ($ClearHistory) {
    $args_list += "--clear-history"
}

python .\scripts\chat_entry.py @args_list
