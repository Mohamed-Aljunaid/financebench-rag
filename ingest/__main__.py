"""Build everything the app needs, in order. Each step skips or redoes work safely.

Run with: uv run python -m ingest
"""

from ingest import chunk, download, extract, index

for step in (download, extract, chunk, index):
    print(f"--- {step.__name__}", flush=True)
    step.main()
