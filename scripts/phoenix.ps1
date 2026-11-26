# Start Phoenix, the local tracing server, at http://localhost:6006.
# Its data stays on E:, its usage statistics are off, and it runs apart from the project's packages.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File scripts\phoenix.ps1
$env:PHOENIX_WORKING_DIR = "E:\cache\phoenix"
$env:PHOENIX_TELEMETRY_ENABLED = "false"
$env:PYTHONUTF8 = "1"  # Phoenix prints symbols the Windows console cannot show otherwise
uvx --from arize-phoenix phoenix serve
