"""Dependency-free HTTP dashboard for persistent RL experiment objects."""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import html
import hashlib
import io
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .experiment_store import ExperimentStore
from .workbench import Workbench, csv_rows, redact


STATIC_DIR = Path(__file__).with_name("web")


class DashboardState:
    def __init__(self, store: ExperimentStore, refresh_seconds: int, source_index: str | Path | None = None, legacy_state_dir: str | None = None) -> None:
        self.store = store
        self.refresh_seconds = refresh_seconds
        self.refresh_lock = threading.Lock()
        self.last_refresh = 0.0
        self.last_error: str | None = None
        self.workbench = Workbench(store, source_index, legacy_state_dir)

    def refresh(self, force: bool = False) -> list[dict]:
        with self.refresh_lock:
            if not force and time.time() - self.last_refresh < self.refresh_seconds:
                return self.store.list_experiments()
            try:
                result = self.store.refresh_all()
                self.last_error = None
                self.last_refresh = time.time()
                return result
            except Exception as error:  # keep the dashboard readable during partial writes
                self.last_error = str(error)
                return self.store.list_experiments()


def _summary(item: dict) -> dict:
    latest = item.get("latest_metrics", {})
    return {
        "experiment_id": item.get("experiment_id"),
        "name": item.get("name"),
        "status": item.get("status"),
        "started_at": item.get("started_at"),
        "updated_at": item.get("updated_at"),
        "finished_at": item.get("finished_at"),
        "config": item.get("config", {}),
        "comparison_readiness": item.get("comparison_readiness", {}),
        "run_manifest": item.get("run_manifest", {}),
        "manifest_missing": item.get("manifest_missing", []),
        "progress": item.get("progress", {}),
        "labels": item.get("labels", []),
        "evaluation_count": item.get("evaluation_count", len(item.get("evaluations", []))),
        "latest_evaluation": item.get("latest_evaluation", item.get("evaluations", [])[-1].get("summary", {}) if item.get("evaluations") else {}),
        "latest_metrics": {
            key: latest.get(key) for key in (
                "reward_mean", "reward_min", "reward_max", "reward_std", "valid_ratio", "positive_ratio", "clip_ratio",
                "entropy", "kl_loss", "grad_norm", "rollouts",
            )
        },
    }


def make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RLExperimentDashboard/0.1"

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                return
            relative = "v2/index.html" if path in ("/v2", "/v2/") else "index.html" if path in ("", "/") else path.lstrip("/")
            candidate = (STATIC_DIR / relative).resolve()
            if not candidate.is_relative_to(STATIC_DIR.resolve()):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if not candidate.is_file():
                candidate = STATIC_DIR / "index.html"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mimetypes.guess_type(candidate.name)[0] or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(candidate.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/v2/"):
                try:
                    self._v2_api(path, {key: values[-1] for key, values in parse_qs(parsed.query).items()})
                except KeyError:
                    self._json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                except (ValueError, OSError) as error:
                    self._json({"error": redact(str(error))}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/health":
                self._json({
                    "ok": state.last_error is None,
                    "last_refresh": state.last_refresh,
                    "error": state.last_error,
                })
                return
            if path == "/api/experiments":
                experiments = state.refresh()
                self._json([_summary(item) for item in experiments])
                return
            if path == "/api/refresh":
                experiments = state.refresh(force=True)
                self._json({"count": len(experiments), "refreshed_at": state.last_refresh})
                return
            if path == "/api/compare":
                experiment_ids = [value for value in parse_qs(parsed.query).get("id", []) if value]
                if len(experiment_ids) != 2:
                    self._json({"error": "exactly two experiment ids are required"}, HTTPStatus.BAD_REQUEST)
                    return
                comparison = state.store.compare_experiments(experiment_ids)
                if comparison is None:
                    self._json({"error": "experiment not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._json(comparison)
                return
            if path.startswith("/api/experiments/"):
                self._experiment_api(path, parse_qs(parsed.query))
                return
            self._static(path)

        def do_POST(self) -> None:
            path = unquote(urlparse(self.path).path)
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                self._json({"error": "origin mismatch"}, HTTPStatus.FORBIDDEN)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("invalid payload size")
                body = json.loads(self.rfile.read(length))
                parts = path.strip("/").split("/")
                if len(parts) != 5 or parts[:3] != ["api", "v2", "runs"] or parts[4] != "settings":
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                state.workbench.discover()
                if not isinstance(body, dict):
                    raise ValueError("settings payload must be an object")
                if "template" in body:
                    self._json(state.workbench.apply_template(parts[3], body["template"]))
                else:
                    self._json(state.workbench.save_settings(parts[3], body))
            except (ValueError, OSError, TypeError) as error:
                self._json({"error": redact(str(error))}, HTTPStatus.BAD_REQUEST)

        def _v2_api(self, path, query):
            workbench = state.workbench
            if path == "/api/v2/compare":
                identities = parse_qs(urlparse(self.path).query).get("id", [])
                result = redact(workbench.compare(identities, query.get("baseline", identities[0] if identities else None), query.get("alignment", "step")))
                if query.get("format") == "html":
                    content = ('<!doctype html><meta charset="utf-8"><title>Run comparison</title><h1>Run comparison</h1><pre>' + html.escape(json.dumps(result, ensure_ascii=False, indent=2)) + '</pre>').encode()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="run-comparison.html"')
                    self.end_headers()
                    self.wfile.write(content)
                else:
                    self._json(result)
                return
            if path == "/api/v2/runs":
                self._json(redact(workbench.list_runs()))
                return
            parts = path.strip("/").split("/")
            if not 4 <= len(parts) <= 5 or parts[:3] != ["api", "v2", "runs"]:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            identity = parts[3]
            action = parts[4] if len(parts) == 5 else "detail"
            if action == "settings":
                workbench.discover()
                self._json(workbench.settings(identity))
            elif action == "detail":
                detail = workbench.detail(identity)
                self._json(redact({key: value for key, value in detail.items() if key != "records"}))
            elif action == "series":
                self._json(workbench.series(identity))
            elif action == "fields":
                self._json(redact(workbench.fields(identity)))
            elif action == "events":
                self._json(workbench.events(identity, query.get("historical") == "true"))
            elif action == "rollouts":
                records = workbench.query(identity, query)
                offset = max(0, int(query.get("offset", 0)))
                limit = min(100, max(1, int(query.get("limit", 25))))
                self._json({"records": redact(records[offset:offset + limit]), "total": len(records), "offset": offset, "limit": limit})
            elif action == "material":
                self._json(workbench.material(identity, query.get("kind", "log"), query.get("text", "")))
            elif action == "export":
                self._v2_export(identity, query)
            elif action == "bundle":
                self._v2_bundle(identity)
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def _v2_bundle(self, identity):
            workbench = state.workbench
            detail = workbench.detail(identity)
            reports = {
                "metrics.json": workbench.series(identity),
                "evaluations.json": [{"checkpoint_step": entry.get("checkpoint_step"), "exit_code": entry.get("exit_code"), "metrics": {key: value for key, value in entry["metrics"].items() if key in {"accuracy", "samples", "split"} and isinstance(value, (int, float, str))}} for entry in detail["evaluations"]],
                "events.json": workbench.events(identity),
            }
            output = io.BytesIO()
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                manifest = {"version": 1, "run": identity, "collected_at": detail["collected_at"], "files": {}, "excluded": ["raw logs", "prompts and responses", "configuration originals", "weights"]}
                for name, value in reports.items():
                    content = json.dumps(redact(value), ensure_ascii=False).encode()
                    archive.writestr(name, content)
                    manifest["files"][name] = hashlib.sha256(content).hexdigest()
                archive.writestr("manifest.json", json.dumps(manifest))
            content = output.getvalue()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="{identity}-evidence.zip"')
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _v2_export(self, identity, query):
            workbench = state.workbench
            detail = workbench.detail(identity)
            kind = query.get("kind", "rollouts")
            if kind == "rollouts":
                rows = workbench.query(identity, query)
            elif kind == "metrics":
                rows = [{"metric": series["key"], "step": step, "value": value} for series in workbench.series(identity) for step, value in series["points"]]
            elif kind in {"log", "config", "environment"}:
                value = workbench.material(identity, kind, query.get("text", ""))
                rows = [{"content": value}]
            elif kind == "events":
                rows = workbench.events(identity)["events"]
            elif kind == "stability":
                stability = detail["stability"]
                rule = next((item for item in stability["evaluations"] if item["rule_name"] == query.get("rule")), None)
                if rule is None:
                    raise ValueError("unknown built-in stability rule")
                rows = [{
                    **rule,
                    "source": "builtin_stability_snapshot",
                    "config_version": stability["config_version"],
                    "evidence_steps": rule.get("window_steps", []),
                    "first_observed_step": None,
                    "first_trigger_step": None,
                }]
            elif kind == "evaluations":
                rows = detail["evaluations"]
            else:
                raise ValueError("unsupported export kind")
            metadata = {"run": identity, "kind": kind, "filters": query, "records": len(rows), "denominator": detail["rollout_count"] if kind == "rollouts" else len(rows), "schema": "workbench-export-v2", "collected_at": detail["collected_at"]}
            format_name = query.get("format", "json")
            if format_name not in {"json", "jsonl", "csv", "txt", "html"}:
                raise ValueError("unsupported export format")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", {"json": "application/json", "jsonl": "application/x-ndjson", "csv": "text/csv", "txt": "text/plain", "html": "text/html"}[format_name] + "; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{identity}-{kind}.{format_name}"')
            self.send_header("X-Export-Metadata", json.dumps(metadata, ensure_ascii=True))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            safe_rows = (redact(row) for row in rows)
            if format_name == "csv":
                chunks = csv_rows(safe_rows)
            elif format_name == "jsonl":
                chunks = (json.dumps(row, ensure_ascii=False) + "\n" for row in safe_rows)
            elif format_name == "txt":
                chunks = [str(rows[0].get("content", "")) if rows else ""]
            elif format_name == "html":
                report_rows = list(safe_rows) if kind in {"metrics", "events", "stability", "evaluations"} else []
                payload = html.escape(json.dumps({"metadata": metadata, "data": report_rows, "raw_material_included": False}, ensure_ascii=False, indent=2))
                chunks = [f'<!doctype html><meta charset="utf-8"><title>Run evidence</title><h1>{html.escape(identity)}</h1><pre>{payload}</pre>']
            else:
                def json_chunks():
                    yield '{"metadata":' + json.dumps(metadata, ensure_ascii=False) + ',"data":['
                    for index, row in enumerate(safe_rows):
                        yield ("," if index else "") + json.dumps(row, ensure_ascii=False)
                    yield "]}"
                chunks = json_chunks()
            for chunk in chunks:
                self.wfile.write(chunk.encode("utf-8"))

        def _experiment_api(self, path: str, query: dict[str, list[str]]) -> None:
            suffix = path.removeprefix("/api/experiments/")
            parts = [part for part in suffix.split("/") if part]
            if not parts:
                self._json({"error": "missing experiment id"}, HTTPStatus.BAD_REQUEST)
                return
            experiment_id = parts[0]
            if len(parts) == 1:
                item = state.store.get_experiment(experiment_id)
                if item is None:
                    state.refresh(force=True)
                    item = state.store.get_experiment(experiment_id)
                if item is None:
                    self._json({"error": "experiment not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._json(item)
                return
            if len(parts) == 2 and parts[1] == "rollouts":
                step = query.get("step", [None])[0]
                limit = query.get("limit", ["12"])[0]
                offset = query.get("offset", ["0"])[0]
                try:
                    step_value = int(step) if step is not None else None
                    limit_value = min(max(int(limit), 1), 100)
                    offset_value = max(int(offset), 0)
                except ValueError:
                    self._json({"error": "invalid step, offset, or limit"}, HTTPStatus.BAD_REQUEST)
                    return
                page = state.store.get_rollout_page(experiment_id, step_value, offset_value, limit_value)
                self._json(page)
                return
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def _static(self, path: str) -> None:
            relative = "v2/index.html" if path in ("/v2", "/v2/") else "index.html" if path in ("", "/") else path.lstrip("/")
            candidate = (STATIC_DIR / relative).resolve()
            try:
                candidate.relative_to(STATIC_DIR.resolve())
            except ValueError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if not candidate.is_file():
                candidate = STATIC_DIR / "index.html"
            content = candidate.read_bytes()
            content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            content = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def _refresh_loop(state: DashboardState, stop: threading.Event) -> None:
    while not stop.wait(state.refresh_seconds):
        state.refresh(force=True)


def serve(
    runs_root: str,
    state_dir: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    refresh_seconds: int = 10,
    stale_seconds: int = 300,
    source_index: str | None = None,
    legacy_state_dir: str | None = None,
) -> None:
    store = ExperimentStore(runs_root, state_dir, stale_seconds=stale_seconds)
    state = DashboardState(store, refresh_seconds, source_index, legacy_state_dir)
    if source_index is None:
        state.refresh(force=True)
    stop = threading.Event()
    worker = threading.Thread(target=_refresh_loop, args=(state, stop), daemon=True)
    if source_index is None:
        worker.start()
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"RL dashboard: http://{host}:{port}")
    print(f"Runs root: {Path(runs_root).resolve()}")
    print(f"State dir: {Path(state_dir).resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the RL experiment dashboard")
    parser.add_argument("--runs-root", required=True, help="Root directory containing training runs")
    parser.add_argument("--state-dir", required=True, help="Persistent state directory outside Git")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--refresh-seconds", type=int, default=10)
    parser.add_argument("--stale-seconds", type=int, default=300)
    parser.add_argument("--source-index", help="Explicit server-relative source mapping for V2")
    parser.add_argument("--legacy-state-dir", help="Read-only source of previous dashboard observation events")
    args = parser.parse_args()
    serve(
        runs_root=args.runs_root,
        state_dir=args.state_dir,
        host=args.host,
        port=args.port,
        refresh_seconds=max(args.refresh_seconds, 2),
        stale_seconds=max(args.stale_seconds, 10),
        source_index=args.source_index,
        legacy_state_dir=args.legacy_state_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
