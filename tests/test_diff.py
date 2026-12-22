import json
import sys

import pytest
from pydantic import ValidationError

from arbiter.cli import main
from arbiter.commands.diff import EvaluationResults, compare_results


def run(query="query", *, passed=True, tool_expected=True, error=False):
    return {
        "query": query,
        "tool_expected": tool_expected,
        "tool_used": True if tool_expected else not passed,
        "grade": ("pass" if passed else "fail") if tool_expected else None,
        "model_raw_response": "__ERROR__: model unavailable" if error else "answer",
    }


def results(models):
    return EvaluationResults.model_validate(
        {"results": {model: {"runs": runs} for model, runs in models.items()}}
    )


@pytest.fixture
def write_results(tmp_path):
    def write(name, models):
        path = tmp_path / name
        path.write_text(
            json.dumps({"results": {model: {"runs": runs} for model, runs in models.items()}}),
            encoding="utf-8",
        )
        return path

    return write


def test_compare_aggregates_repeats_and_ignores_run_order():
    old = results(
        {"model": [run("regress"), run("regress"), run("improve", passed=False), run("same")]}
    )
    new = results(
        {
            "model": [
                run("same"),
                run("improve"),
                run("regress", passed=False),
                run("regress"),
                run("same"),
                run("regress"),
            ]
        }
    )

    changes = {change.query: change for change in compare_results(old, new).changes}

    assert changes["regress"].status == "regression"
    assert changes["regress"].old.rate == 1
    assert changes["regress"].new.rate == pytest.approx(2 / 3)
    assert changes["regress"].new.total == 3
    assert changes["improve"].status == "improvement"
    assert changes["same"].status == "unchanged"


def test_compare_separates_tool_use_and_abstention_and_counts_errors():
    old = results({"model": [run(), run(tool_expected=False), run("error", tool_expected=False)]})
    new = results(
        {
            "model": [
                run(),
                run(tool_expected=False, passed=False),
                run("error", tool_expected=False, error=True),
            ]
        }
    )

    changes = compare_results(old, new).changes

    assert len(changes) == 3
    assert sum(change.status == "regression" for change in changes) == 2
    assert next(change for change in changes if change.tool_expected).status == "unchanged"
    assert all(change.new.passed == 0 for change in changes if not change.tool_expected)
    error_change = compare_results(
        results({"model": [run()]}), results({"model": [run(error=True)]})
    ).changes[0]
    assert error_change.status == "regression"


def test_compare_reports_coverage_without_cross_model_matching():
    old = results({"common": [run("removed"), run("same")], "removed-model": [run()]})
    new = results(
        {"common": [run("same"), run("added")], "added-model": [run(passed=False)], "empty": []}
    )

    comparison = compare_results(old, new)

    assert comparison.added_models == ["added-model", "empty"]
    assert comparison.removed_models == ["removed-model"]
    assert comparison.common_models == ["common"]
    assert [(change.model, change.query, change.status) for change in comparison.changes] == [
        ("added-model", "query", "added"),
        ("common", "added", "added"),
        ("common", "removed", "removed"),
        ("common", "same", "unchanged"),
        ("removed-model", "query", "removed"),
    ]


@pytest.mark.parametrize("fail_on_regression", [False, True])
def test_main_diff_reports_regression_and_ci_exit(
    write_results, monkeypatch, capsys, fail_on_regression
):
    old = write_results("old.json", {"model": [run("convert"), run("convert")]})
    new = write_results("new.json", {"model": [run("convert"), run("convert", passed=False)]})
    arguments = ["arbiter", "diff", str(old), str(new)]
    if fail_on_regression:
        arguments.append("--fail-on-regression")
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setenv("COLUMNS", "160")

    if fail_on_regression:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
    else:
        main()

    output = capsys.readouterr().out
    assert "Regressions: 1" in output
    assert "convert" in output
    assert "100.0% (2/2)" in output
    assert "50.0% (1/2)" in output
    assert "-50.0 pp" in output


def test_main_diff_no_regressions_and_coverage_changes(write_results, monkeypatch, capsys):
    old = write_results("old.json", {"model": [run("improve", passed=False), run("removed")]})
    new = write_results("new.json", {"model": [run("improve"), run("added")]})
    monkeypatch.setattr(
        sys, "argv", ["arbiter", "diff", str(old), str(new), "--fail-on-regression"]
    )

    main()

    output = capsys.readouterr().out
    assert "Regressions: 0 | Improvements: 1" in output
    assert "Added cases (not compared)" in output
    assert "Removed cases (not compared)" in output


def test_main_diff_no_overlap_warns(write_results, monkeypatch, capsys):
    old = write_results("old.json", {"old-model": [run()]})
    new = write_results("new.json", {"new-model": [run()]})
    monkeypatch.setattr(sys, "argv", ["arbiter", "diff", str(old), str(new)])

    main()

    output = capsys.readouterr().out
    assert "Added models: new-model" in output
    assert "Removed models: old-model" in output
    assert "No models in common" in output
    assert "No matching cases" in output


@pytest.mark.parametrize(
    ("old_models", "new_models"),
    [
        ({"model": [run("old")]}, {"model": [run("new")]}),
        ({"model": []}, {"model": []}),
        ({}, {}),
    ],
)
def test_main_diff_no_matching_cases_does_not_invent_regressions(
    write_results, monkeypatch, capsys, old_models, new_models
):
    old = write_results("old.json", old_models)
    new = write_results("new.json", new_models)
    monkeypatch.setattr(
        sys, "argv", ["arbiter", "diff", str(old), str(new), "--fail-on-regression"]
    )

    main()

    output = capsys.readouterr().out
    assert "Regressions: 0" in output
    assert "No matching cases" in output


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        "{}",
        '{"results": []}',
        '{"results": {"model": {}}}',
        '{"results": {"model": {"runs": "invalid"}}}',
        '{"results": {"model": {"runs": [{}]}}}',
        b"\xff",
    ],
)
def test_main_diff_invalid_files_exit_cleanly(
    tmp_path, write_results, monkeypatch, capsys, content
):
    bad = tmp_path / "bad.json"
    if isinstance(content, bytes):
        bad.write_bytes(content)
    else:
        bad.write_text(content, encoding="utf-8")
    good = write_results("good.json", {})
    monkeypatch.setattr(sys, "argv", ["arbiter", "diff", str(good), str(bad)])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "Error reading results" in output
    assert "bad.json" in output


def test_main_diff_missing_file_exits(write_results, monkeypatch, capsys, tmp_path):
    good = write_results("good.json", {})
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(sys, "argv", ["arbiter", "diff", str(missing), str(good)])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    assert "Error reading results" in capsys.readouterr().out


@pytest.mark.parametrize(
    "overrides",
    [
        {"tool_expected": "true"},
        {"tool_used": 0},
        {"query": None},
        {"grade": "unknown"},
        {"grade": None},
        {"tool_expected": False, "grade": "pass"},
    ],
)
def test_invalid_run_fields_are_rejected(overrides):
    attempt = run()
    attempt.update(overrides)

    with pytest.raises(ValidationError):
        EvaluationResults.model_validate_json(
            json.dumps({"results": {"model": {"runs": [attempt]}}})
        )
