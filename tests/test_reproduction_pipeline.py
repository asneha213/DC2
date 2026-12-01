"""Dependency closure and safe reuse for the source-only figure pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from reproduction import __main__ as pipeline


def test_individual_figures_schedule_their_training(tmp_path):
    cfg = pipeline.configuration(tmp_path, "manuscript")
    for figure in "23":
        tasks = pipeline.plan([figure], False, cfg)
        assert sum(stage == "tracking_train" for stage, _ in tasks) == 50
        assert tasks.index(("tracking_evaluate", ())) > 49
        assert tasks[-1] == ("figure" + figure, ())
    tasks = pipeline.plan(["6"], False, cfg)
    assert sum(s == "navigation_train" for s, _ in tasks) == 30
    assert sum(s == "navigation_silencing" for s, _ in tasks) == 10
    assert sum(s == "bold_fit" for s, _ in tasks) == 30
    assert sum(s == "bold_permutations" for s, _ in tasks) == 30
    assert tasks.index(("silencing_summary", ())) < tasks.index(("figure6", ()))


def test_all_figures_share_training_and_add_separate_lesion_cohort(tmp_path):
    cfg = pipeline.configuration(tmp_path, "manuscript")
    tasks = pipeline.plan(list("123456"), True, cfg)
    assert len(tasks) == len(set(tasks))
    assert sum(s == "navigation_train" for s, _ in tasks) == 30
    assert sum(s == "lesion_train" for s, _ in tasks) == 10
    assert sum(s == "tracking_train" for s, _ in tasks) == 50
    assert tasks.index(("lesion_train", ("18",))) > tasks.index(
        ("navigation_train", ("18",))
    )


def test_resume_verifies_outputs_and_rejects_different_configuration(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline, "source_identity", lambda: "source-v1")
    monkeypatch.setattr(pipeline.platform, "platform", lambda: "test platform")
    calls = []

    def worker(command, **kwargs):
        calls.append(command)
        receipt = Path(command[command.index("--receipt") + 1])
        output = tmp_path / "figures/figure1.pdf"
        output.write_bytes(b"fixture")
        receipt.write_text(json.dumps([str(output)]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, "run", worker)
    args = ["run", "--out", str(tmp_path), "--figures", "1", "--profile", "smoke"]
    pipeline.main(args)
    pipeline.main(args)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="configuration/source differs"):
        pipeline.main(args[:-1] + ["manuscript"])
    (tmp_path / "figures/figure1.pdf").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="missing or changed"):
        pipeline.main(args)
    assert len(calls) == 1


def test_failed_worker_is_never_marked_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "source_identity", lambda: "source-v1")
    monkeypatch.setattr(pipeline.platform, "platform", lambda: "test platform")
    monkeypatch.setattr(
        pipeline.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1)
    )
    with pytest.raises(RuntimeError, match="figure1 failed"):
        pipeline.main(["run", "--out", str(tmp_path), "--figures", "1"])
    assert not list((tmp_path / "completed").glob("*.json"))
