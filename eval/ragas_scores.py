"""Add Ragas faithfulness and context relevance to the baseline results.

Needs data/eval/baseline.jsonl from eval.run. Run with: uv run python -m eval.ragas_scores
"""

import asyncio
import json
import math
import os
import re
import sys
import warnings
from datetime import date

os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # must be set before ragas is imported
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*ragas.metrics")

from langchain_core.outputs import Generation, LLMResult  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.exceptions import RagasException  # noqa: E402
from ragas.llms.base import BaseRagasLLM  # noqa: E402
from ragas.metrics import ContextRelevance, Faithfulness  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402

from config import ROOT, settings  # noqa: E402
from ingest.download import load_jsonl  # noqa: E402
from llm.base import LLMError  # noqa: E402
from llm.client import LLM, load_llm  # noqa: E402


class RagasAdapter(BaseRagasLLM):
    """Let Ragas use our LLM, with its cache, rate limit and retries."""

    def __init__(self, llm: LLM):
        # Our LLM already retries, so Ragas should not.
        super().__init__(run_config=RunConfig(max_retries=1))
        self.llm = llm
        # Ragas turns errors into blank scores, so keep them to stop the run.
        self.failure: LLMError | None = None

    def generate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        """Answer one prompt; n and temperature are fixed by our LLM."""
        try:
            text = self.llm.generate(prompt.to_string())
        except LLMError as error:
            self.failure = error
            raise
        return LLMResult(generations=[[Generation(text=text)]])

    async def agenerate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        """Answer one prompt. Requests run one at a time anyway."""
        return self.generate_text(prompt)

    def is_finished(self, response):
        """Our providers raise when they get no complete text."""
        return True


def without_citations(text: str) -> str:
    """Remove readable citations, which the excerpts cannot support as claims."""
    return re.sub(r"\s*\[[^\[\]]*, p\. \d+\]", "", text)


def score(metric, sample: SingleTurnSample, adapter: RagasAdapter) -> float | None:
    """Return a score, or None when Ragas could not read the model's reply."""
    try:
        value = asyncio.run(metric.single_turn_ascore(sample))
    except RagasException:
        value = math.nan
    if adapter.failure:
        raise adapter.failure
    return None if math.isnan(value) else float(value)


def average(values: list[float | None]) -> str:
    """Format the mean of the scores that exist, and how many there are."""
    valid = [v for v in values if v is not None]
    return f"{sum(valid) / len(valid):.2f} ({len(valid)}/{len(values)} scored)" if valid else "-"


def report(rows: list[dict], model: str) -> str:
    """Write the averages as Markdown."""
    faithful = [r["faithfulness"] for r in rows if r["verdict"] != "not found"]
    return (
        "# Baseline: Ragas metrics\n\n"
        f"{date.today()}, scored by `{model}`, from 0 (worst) to 1 (best).\n\n"
        "| Metric | Average |\n|---|---|\n"
        f"| Faithfulness (answered questions only) | {average(faithful)} |\n"
        f"| Context relevance (all questions) | {average([r['context_relevance'] for r in rows])} |\n"
    )


def main() -> None:
    """Score every row, then write the results."""
    directory = settings.data_dir / "eval"
    rows = load_jsonl(directory / "baseline.jsonl")
    llm = load_llm()
    adapter = RagasAdapter(llm)
    faithfulness, relevance = Faithfulness(llm=adapter), ContextRelevance(llm=adapter)
    for number, row in enumerate(rows, 1):
        sample = SingleTurnSample(
            user_input=row["question"],
            response=without_citations(row["answer"]),
            retrieved_contexts=row["contexts"],
        )
        answered = row["verdict"] != "not found"
        try:
            row["faithfulness"] = score(faithfulness, sample, adapter) if answered else None
            row["context_relevance"] = score(relevance, sample, adapter)
        except LLMError as error:
            sys.exit(f"Stopped at question {number}: {error}\nRun again later to continue.")
        print(
            f"[{number}/{len(rows)}] {row['id']}: {row['faithfulness']} "
            f"{row['context_relevance']}",
            flush=True,
        )
    keys = ("id", "verdict", "faithfulness", "context_relevance")
    lines = [json.dumps({k: row[k] for k in keys}) + "\n" for row in rows]
    (directory / "ragas.jsonl").write_text("".join(lines), encoding="utf-8")
    table = report(rows, llm.provider.name)
    (ROOT / "eval" / "reports" / "ragas.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
