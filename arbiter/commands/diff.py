"""Compare observed case pass rates between saved evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from rich.console import Console
from rich.table import Table
from rich.text import Text


class ResultRun(BaseModel):
    """Fields needed to score a recorded evaluation attempt."""

    model_config = ConfigDict(strict=True)

    query: str
    tool_expected: bool
    tool_used: bool
    grade: Literal["pass", "fail"] | None
    model_raw_response: str

    @model_validator(mode="after")
    def validate_grade(self) -> ResultRun:
        if self.tool_expected != (self.grade is not None):
            raise ValueError("tool-use runs need a pass/fail grade; abstention runs need null")
        return self

    @property
    def passed(self) -> bool:
        if self.model_raw_response.startswith("__ERROR__:"):
            return False
        return self.grade == "pass" if self.tool_expected else not self.tool_used


class ModelResults(BaseModel):
    runs: list[ResultRun]


class EvaluationResults(BaseModel):
    """Accept execute's result structure, ignoring fields not used for comparison."""

    results: dict[str, ModelResults]


@dataclass(frozen=True)
class CaseScore:
    passed: int
    total: int

    @property
    def rate(self) -> float:
        return self.passed / self.total


@dataclass(frozen=True)
class CaseChange:
    model: str
    query: str
    tool_expected: bool
    old: CaseScore | None
    new: CaseScore | None

    @property
    def status(self) -> str:
        if self.old is None:
            return "added"
        if self.new is None:
            return "removed"
        if self.new.rate < self.old.rate:
            return "regression"
        if self.new.rate > self.old.rate:
            return "improvement"
        return "unchanged"


@dataclass(frozen=True)
class EvaluationDiff:
    changes: list[CaseChange]
    added_models: list[str]
    removed_models: list[str]
    common_models: list[str]


def score_cases(runs: list[ResultRun]) -> dict[tuple[str, bool], CaseScore]:
    """Group repeats by exact query text and whether tool use is expected."""
    scores: dict[tuple[str, bool], CaseScore] = {}
    for run in runs:
        key = (run.query, run.tool_expected)
        previous = scores.get(key, CaseScore(0, 0))
        scores[key] = CaseScore(previous.passed + int(run.passed), previous.total + 1)
    return scores


def compare_results(old: EvaluationResults, new: EvaluationResults) -> EvaluationDiff:
    """Compare cases within each model without aligning individual iterations."""
    changes = []
    for model in sorted(old.results.keys() | new.results.keys()):
        old_model = old.results.get(model)
        new_model = new.results.get(model)
        old_cases = score_cases(old_model.runs) if old_model is not None else {}
        new_cases = score_cases(new_model.runs) if new_model is not None else {}
        for query, tool_expected in sorted(old_cases.keys() | new_cases.keys()):
            key = (query, tool_expected)
            changes.append(
                CaseChange(model, query, tool_expected, old_cases.get(key), new_cases.get(key))
            )
    return EvaluationDiff(
        changes=changes,
        added_models=sorted(new.results.keys() - old.results.keys()),
        removed_models=sorted(old.results.keys() - new.results.keys()),
        common_models=sorted(old.results.keys() & new.results.keys()),
    )


def load_results(path: Path) -> EvaluationResults:
    results: EvaluationResults = EvaluationResults.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    return results


def _format_score(score: CaseScore | None) -> str:
    if score is None:
        return "-"
    return f"{score.rate:.1%} ({score.passed}/{score.total})"


def render_diff(comparison: EvaluationDiff, console: Console) -> None:
    """Render changed cases and coverage changes without hiding missing cases."""
    regressions = sum(change.status == "regression" for change in comparison.changes)
    improvements = sum(change.status == "improvement" for change in comparison.changes)
    unchanged = sum(change.status == "unchanged" for change in comparison.changes)
    console.print(
        f"Regressions: {regressions} | Improvements: {improvements} | Unchanged: {unchanged}"
    )
    console.print("Pass rates aggregate repeats; deltas are new minus old in percentage points.")
    if not comparison.common_models:
        console.print("No models in common; no regressions can be compared.", style="yellow")
    for label, models in (
        ("Added models", comparison.added_models),
        ("Removed models", comparison.removed_models),
    ):
        if models:
            console.print(f"{label}: {', '.join(models)}", markup=False)

    for status, title in (
        ("regression", "Regressions"),
        ("improvement", "Improvements"),
        ("added", "Added cases (not compared)"),
        ("removed", "Removed cases (not compared)"),
    ):
        changes = [change for change in comparison.changes if change.status == status]
        for model in sorted({change.model for change in changes}):
            table = Table(title=Text(f"{title}: {model}"))
            for column in ("Case", "Query", "Old", "New", "Delta"):
                table.add_column(column, overflow="fold")
            for change in changes:
                if change.model != model:
                    continue
                delta = (
                    f"{(change.new.rate - change.old.rate) * 100:+.1f} pp"
                    if change.old is not None and change.new is not None
                    else "-"
                )
                table.add_row(
                    *(
                        Text(cell)
                        for cell in (
                            "tool-use" if change.tool_expected else "abstention",
                            change.query,
                            _format_score(change.old),
                            _format_score(change.new),
                            delta,
                        )
                    )
                )
            console.print(table)
    if not any(change.old is not None and change.new is not None for change in comparison.changes):
        console.print("No matching cases; no pass-rate comparisons were made.", style="yellow")


def diff_command(old_file: Path, new_file: Path, fail_on_regression: bool = False) -> None:
    """Compare two saved results files without running models or MCP servers."""
    console = Console(highlight=False)
    loaded = []
    for path in (old_file, new_file):
        try:
            loaded.append(load_results(path))
        except (OSError, UnicodeError, ValidationError) as exc:
            console.print(f"Error reading results {path}: {exc}", style="red", markup=False)
            raise SystemExit(1) from exc

    comparison = compare_results(loaded[0], loaded[1])
    console.print(f"Evaluation diff: {old_file} -> {new_file}", markup=False)
    render_diff(comparison, console)
    if fail_on_regression and any(change.status == "regression" for change in comparison.changes):
        raise SystemExit(1)
