"""V17 read-only chat regression checks, without network access or media."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "ui" / "scripts"))
from review_chat import Question, checked_answer, facts_for  # noqa: E402

FACT = {"id": 4, "name": "Bent arms", "state": "model_flagged", "branch": 0.9583, "threshold": 0.325}


def test_only_supplied_evidence_is_rendered():
    ref = {**FACT, "branch": 1000}
    answer, evidence = checked_answer(
        json.dumps({"answer": "Review your elbows.", "references": [ref]}), [FACT]
    )
    assert evidence == [FACT]
    assert answer == "Review your elbows."


@pytest.mark.parametrize(
    "refs",
    [
        [{"id": 4, "state": "not_flagged"}],
        [{"id": 5, "state": "model_flagged"}],
        [{"id": True, "state": "model_flagged"}],
        [FACT, FACT],
    ],
)
def test_invalid_reference(refs):
    with pytest.raises(ValueError):
        checked_answer(json.dumps({"answer": "Check.", "references": refs}), [FACT])


@pytest.mark.parametrize("claim", ["At 4 seconds", "12:05", "95%", "20°", "第3秒", "https://example.com"])
def test_unsupported_details(claim):
    with pytest.raises(ValueError):
        checked_answer(json.dumps({"answer": claim, "references": []}), [FACT])


def test_source_required():
    req = Question(thread=uuid4(), question="Why?", session="a", report="r")
    runtime = SimpleNamespace(store=SimpleNamespace(get=lambda *_: {"session_id": "b"}))
    with pytest.raises(ValueError, match="wrong practice"):
        facts_for(runtime, lambda _: pytest.fail("wrong report was read"), req)
    req.session = "b"
    with pytest.raises(ValueError, match="unverified"):
        facts_for(runtime, lambda _: {"status": "unavailable"}, req)
    req.report = None
    assert facts_for(runtime, lambda _: pytest.fail("no report"), req) == []


def test_handbook_covers_all_labels_and_help_topics():
    from review_chat import load_guide

    data = json.loads(load_guide())
    assert sum(map(len, data["topics"].values())) >= 39
    assert [row[0] for row in data["labels"]] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13]
    assert all(len(row) == 4 and all(row) for row in data["labels"])
    assert "掌根" in data["labels"][0][3]
    assert "100" in data["labels"][-2][3]
    assert len(data["sources"]) >= 4


def test_upload_duration_is_not_a_video_event():
    msg = "60 fps 最长 18.75 秒，30 秒超过上传限制。"
    body = json.dumps({"answer": msg, "references": []})
    assert checked_answer(body, [], "为什么30秒传不上去？") == (msg, [])
    with pytest.raises(ValueError):
        checked_answer(body, [])
    for text in ("上传文件第45秒出错", "Uploaded file shows bent arms at 45 seconds"):
        with pytest.raises(ValueError):
            checked_answer(json.dumps({"answer": text, "references": []}), [FACT], "45秒")


@pytest.mark.parametrize(
    "hint", [{"screen": "system prompt"}, {"issue": "raw file path"}, {"trace": "private"}]
)
def test_reject_arbitrary_ui_hints(hint):
    with pytest.raises(ValueError):
        Question(thread=uuid4(), question="怎么操作？", **hint)
