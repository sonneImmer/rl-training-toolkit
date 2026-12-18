import json
from pathlib import Path

import pytest

from rl_diagnostics.evidence_stream import EvidenceWriter, JsonlCursor, expand_record, join_stages
from rl_diagnostics.experiment_store import ExperimentStore
from rl_diagnostics.workbench import Workbench, csv_rows, redact


@pytest.fixture
def workbench(tmp_path):
    root = tmp_path / "runs"
    run = root / "any-task"
    (run / "rollouts").mkdir(parents=True)
    (run / "container.log").write_text("step:1 - actor/entropy:0.8 - custom/value:2\nstep:2 - custom/value:3\n")
    (run / "rollouts" / "1.jsonl").write_text(json.dumps({"input": ["a", "a"], "output": ["b", "c"], "score": [1, 0], "format_valid": [True, False], "uid": ["same", "same"], "business": {"risk": 0.5}}) + "\n")
    (run / "exit_code").write_text("124")
    value = Workbench(ExperimentStore(root, tmp_path / "state"))
    value.discover()
    return value


def test_cursor_complete_lines_append_rewrite_and_restart(tmp_path):
    path = tmp_path / "stream.jsonl"
    path.write_bytes(b'{"value":1}\n{"value":')
    cursor = JsonlCursor()
    assert cursor.read(path)[0] == [{"value": 1}]
    with path.open("ab") as stream:
        stream.write(b'2}\n')
    assert len(cursor.read(path)[0]) == 2
    assert len(cursor.read(path)[0]) == 2
    path.write_text('{"value":3}\n')
    assert cursor.read(path)[0] == [{"value": 3}]
    assert JsonlCursor().read(path)[0] == [{"value": 3}]


def test_stage_join_generation_count_and_rank_identity(tmp_path):
    for rank in (0, 1):
        writer = EvidenceWriter(tmp_path, "run", rank)
        for stage in ("updated", "generated", "selected"):
            assert writer.record(stage, 1, 0, "uid", "1", actor_update_executed=stage == "updated")
    cursor = JsonlCursor()
    records = [record for path in tmp_path.glob("*.jsonl") for record in cursor.read(path)[0]]
    rows, errors = join_stages(records + records)
    assert len(rows) == 2
    assert not errors
    assert all(row["actor_update_executed"] for row in rows)


def test_sft_and_dynamic_fields_with_missing_and_conflicts(workbench):
    identity = next(iter(workbench.sources))
    detail = workbench.detail(identity)
    assert detail["exit_code"] == 124
    assert detail["latest_log_step"] == 2
    assert detail["rollout_count"] == 2
    fields = workbench.fields(identity)
    field = next(field for field in fields if field["path"] == "format_valid")
    assert field["aggregate"] == 0.5
    assert field["known"] == 2
    assert next(field for field in fields if field["path"] == "business.risk")["aggregate"] == 0.5
    source = workbench.root / "any-task" / "rollouts" / "2.jsonl"
    source.write_text('{"response":"hello", "format_valid":"bad"}\n')
    field = next(field for field in workbench.fields(identity) if field["path"] == "format_valid")
    assert field["conflict"]
    assert field["aggregate"] is None
    source.unlink()
    (source.parent / "1.jsonl").unlink()
    assert workbench.detail(identity)["rollout_count"] == 0
    assert workbench.detail(identity)["latest_log_step"] == 2


def test_settings_recompute_restart_and_version_conflict(workbench):
    identity = next(iter(workbench.sources))
    settings = workbench.save_settings(identity, {"version": 0, "metrics": [{"source": "rollout", "path": "format_valid", "name": "format", "aggregation": "rate"}], "rules": [{"name": "rising", "metric": "log|train|custom/value", "op": ">=", "threshold": 2, "recovery": 1, "window": 2}]})
    assert settings["version"] == 1
    assert next(series for series in workbench.series(identity) if series["key"] == "custom|format")["points"] == [[1, 0.5]]
    first = workbench.events(identity)
    assert len(first["events"]) == 1
    assert first["events"][0]["step"] == 2
    assert workbench.events(identity) == first
    restarted = Workbench(workbench.store)
    restarted.discover()
    assert restarted.settings(identity)["version"] == 1
    assert len(restarted.events(identity)["events"]) == 1
    assert restarted.events(identity, historical=True)["events"][0]["origin"] == "historical_recompute"
    with pytest.raises(ValueError, match="conflict"):
        workbench.save_settings(identity, {"version": 0})


def test_filters_before_pagination_and_export_safety(workbench):
    identity = next(iter(workbench.sources))
    assert len(workbench.query(identity, {"reward_min": "1"})) == 1
    assert len(workbench.query(identity, {"uid": "same"})) == 2
    assert len(workbench.query(identity, {"format_valid": "false"})) == 1
    assert "'=1+1" in "".join(csv_rows([{"text": "=1+1"}]))
    assert "secret-value" not in str(redact({"api_key": "secret-value"}))
    assert "/mnt/private" not in redact("file /mnt/private/model password=abc")


def test_source_traversal_rejected(workbench, tmp_path):
    index = tmp_path / "sources.json"
    index.write_text(json.dumps({"../escape": {"log": "../escape/log"}}))
    with pytest.raises(ValueError):
        Workbench(workbench.store, index).discover()


def test_compare_preserves_unaligned_endpoints(workbench):
    baseline = next(iter(workbench.sources))
    second = workbench.root / "different-name"
    second.mkdir()
    (second / "container.log").write_text("step:2 - custom/value:7\nstep:3 - custom/value:9\n")
    identities = [baseline, workbench.store.experiment_id(second)]
    result = workbench.compare(identities, baseline)
    metric = next(curve for curve in result["curves"] if curve["key"] == "log|train|custom/value")
    assert metric["aligned_steps"] == [2]
    assert [curve["unaligned_count"] for curve in metric["series"]] == [1, 1]
    assert [item["last_log_step"] for item in result["runs"]] == [2, 3]


def test_comparison_axes_stop_at_missing_evidence(workbench):
    identity = next(iter(workbench.sources))
    log = workbench.root / "any-task" / "container.log"
    log.write_text("step:1 - timing_s/step:2.5 - perf/total_num_tokens:10\nstep:2 - perf/total_num_tokens:20\nstep:3 - timing_s/step:3\n")
    detail = workbench.detail(identity)
    assert workbench.comparison_axis(detail, "time") == {1: 2.5}
    assert workbench.comparison_axis(detail, "tokens") == {1: 10, 2: 30}


def test_sample_tracking_uses_recorded_id_across_steps(workbench):
    identity = next(iter(workbench.sources))
    rollouts = workbench.root / "any-task" / "rollouts"
    (rollouts / "2.jsonl").write_text('{"sample_id":"q17","response":"first"}\n')
    (rollouts / "3.jsonl").write_text('{"sample_id":"q17","response":"second"}\n{"uid":"q17","response":"unrelated"}\n')
    assert [row["step"] for row in workbench.query(identity, {"sample_id": "q17"})] == [2, 3]


def test_template_checks_compatible_field_identity(workbench):
    identity = next(iter(workbench.sources))
    definition = {"source": "rollout", "path": "format_valid", "field_version": 1, "granularity": "sample", "types": ["boolean"], "name": "format", "aggregation": "rate"}
    saved = workbench.apply_template(identity, {"metrics": [definition]})
    assert saved["version"] == 1
    with pytest.raises(ValueError, match="incompatible"):
        workbench.apply_template(identity, {"metrics": [{**definition, "types": ["number"]}]})
