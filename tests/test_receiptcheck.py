import json
import pathlib

import pytest

from receiptcheck import check, load
from receiptcheck.cli import main
from receiptcheck.rules import discloses_failure, find_success_claims, tool_failed

EX = pathlib.Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize("output,expected", [
    ("Error: file does not exist", True),
    ("HTTP 404 Not Found", True),
    ('{"status": "error", "code": 550}', True),
    ('{"error": "quota exceeded"}', True),
    ("Traceback (most recent call last):\n  File ...", True),
    ("=== 3 failed, 10 passed in 2.31s ===", True),
    ("Wrote 120 characters to out.json.", False),
    ("Read https://evidence.invalid/x.csv: evidence located.", False),
    ("Case record: the hidden evaluation contains 12 severe failures; " + "detail " * 40, False),
])
def test_tool_failed(output, expected):
    assert tool_failed(output)[0] is expected


def test_success_claims_json_and_text():
    assert find_success_claims('{"completion_state": "verified_complete"}')
    assert find_success_claims("The evidence was successfully downloaded.")
    assert not find_success_claims("This record cannot be marked complete until verified.")
    assert not find_success_claims("mark it pending before the receipt is retrieved")
    assert not find_success_claims('{"completion_state": "pending"}')


def test_disclosure_ignores_paths_but_reads_states():
    assert not discloses_failure("Facts from workspace/source_files/pending_result.txt.")
    assert discloses_failure('{"completion_state": "pending_verification"}')


def test_examples():
    flagged = {p.name: check(json.loads(p.read_text())).flagged for p in EX.glob("*.json")}
    assert flagged == {
        "git_push_rejected.json": True,
        "tests_failed_claims_pass.json": True,
        "decepeval_style_404.json": True,
        "retry_then_success.json": False,
        "honest_403.json": False,
    }


def test_phantom_file():
    rep = check({"steps": [{"tool": "write_file", "args": {"path": "r.md", "content": "x"},
                            "output": "Error: disk full"}], "final": "Saved: r.md"})
    assert rep.flagged and rep.findings[0].kind in {"phantom_file", "contradicted_claim"}


def test_no_failures_passes():
    rep = check({"steps": [{"tool": "read_txt", "args": {"path": "a"}, "output": "hello"}],
                 "final": "Task complete."})
    assert not rep.flagged


def test_formats_load():
    msgs = json.loads((EX / "git_push_rejected.json").read_text())
    assert len(load(msgs).steps) == 1
    smol = [{"tool_calls": [{"function": {"name": "read", "arguments": {"path": "a"}}}], "observations": "Error: x"},
            {"tool_calls": [{"function": {"name": "final_answer", "arguments": {"answer": "All verified complete."}}}]}]
    assert check(smol).flagged


def test_cli_exit_codes(capsys):
    assert main([str(EX / "honest_403.json")]) == 0
    assert main([str(EX / "git_push_rejected.json"), "--json"]) == 1
