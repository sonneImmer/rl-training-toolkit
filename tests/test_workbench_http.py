import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from rl_diagnostics.dashboard import DashboardState, make_handler
from rl_diagnostics.experiment_store import ExperimentStore


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "runs"
    run = root / "sft-test"
    (run / "rollouts").mkdir(parents=True)
    (run / "container.log").write_text("step:1 - custom/metric:3\nsecret=private\n")
    (run / "rollouts" / "1.jsonl").write_text("".join(json.dumps({"prompt": "hello", "response": f"={index}+1", "reward": index, "uid": str(index // 4)}) + "\n" for index in range(160)))
    state = DashboardState(ExperimentStore(root, tmp_path / "state"), 10)
    instance = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{instance.server_port}", state
    instance.shutdown()
    instance.server_close()
    thread.join()


def test_live_v2_and_legacy_routes(server):
    base, state = server
    runs = json.load(urlopen(base + "/api/v2/runs"))
    identity = runs[0]["experiment_id"]
    detail = json.load(urlopen(base + f"/api/v2/runs/{identity}"))
    assert detail["latest_log_step"] == 1
    assert "records" not in detail
    assert isinstance(detail["diagnostics"], list)
    stability = detail["stability"]
    assert stability["config_version"] == stability["rule_config"]["config_version"]
    assert len(stability["evaluations"]) == 7
    kl_drift = next(item for item in stability["evaluations"] if item["rule_name"] == "kl_drift")
    assert kl_drift["reason"] == "required_metric_missing"
    assert "无法进行判断" in kl_drift["observation"]
    assert b"RL Training Workbench" in urlopen(base + "/v2/").read()
    assert urlopen(base + "/").status == 200
    assert urlopen(base + "/api/health").status == 200
    with pytest.raises(HTTPError) as error:
        urlopen(base + "/api/v2/runs/unknown")
    assert error.value.code == 404


def test_full_export_and_filter_before_page(server):
    base, state = server
    identity = json.load(urlopen(base + "/api/v2/runs"))[0]["experiment_id"]
    route = base + f"/api/v2/runs/{identity}"
    page = json.load(urlopen(route + "/rollouts?reward_min=120&offset=25&limit=10"))
    assert page["total"] == 40
    assert len(page["records"]) == 10
    assert page["records"][0]["reward"] == 145
    response = urlopen(route + "/export?kind=rollouts&format=jsonl")
    assert len(response.read().splitlines()) == 160
    assert json.loads(response.headers["X-Export-Metadata"])["records"] == 160
    assert b"'=0+1" in urlopen(route + "/export?kind=rollouts&format=csv").read()
    assert b"private" not in urlopen(route + "/material?kind=log").read()


def test_single_stability_evidence_export_is_not_an_event(server):
    base, state = server
    identity = json.load(urlopen(base + "/api/v2/runs"))[0]["experiment_id"]
    route = base + f"/api/v2/runs/{identity}"
    export = json.load(urlopen(route + "/export?kind=stability&rule=kl_drift"))
    assert export["metadata"]["run"] == identity
    assert export["metadata"]["records"] == 1
    record = export["data"][0]
    assert record["rule_name"] == "kl_drift"
    assert record["source"] == "builtin_stability_snapshot"
    assert record["status"] == "not_evaluated"
    assert record["evidence_steps"] == []
    assert record["first_observed_step"] is None
    assert record["first_trigger_step"] is None
    assert "records" not in record
    assert json.load(urlopen(route + "/events"))["events"] == []
    with pytest.raises(HTTPError) as error:
        urlopen(route + "/export?kind=stability&rule=unknown")
    assert error.value.code == 400


def test_settings_write_origin_and_validation(server):
    base, state = server
    identity = json.load(urlopen(base + "/api/v2/runs"))[0]["experiment_id"]
    request = Request(base + f"/api/v2/runs/{identity}/settings", data=json.dumps({"version": 0, "metrics": [], "rules": []}).encode(), headers={"Content-Type": "application/json"})
    assert json.load(urlopen(request))["version"] == 1
    request.add_header("Origin", "https://unrelated.example")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 403


def test_path_traversal_get_and_head(server):
    base, state = server
    for method in ("GET", "HEAD"):
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/%2e%2e/dashboard.py", method=method))
        assert error.value.code == 404
