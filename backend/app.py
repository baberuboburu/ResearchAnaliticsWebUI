from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import pandas as pd
from pandas.errors import ParserError
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

try:
  from .analysis_interface import OutputMode, first_png_as_binary, pngs_as_base64
except ImportError:
  from analysis_interface import OutputMode, first_png_as_binary, pngs_as_base64

BASE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = BASE_DIR / "scripts"
UPLOAD_DIR = BASE_DIR / "tmp" / "uploads"
JOBS_DIR = BASE_DIR / "tmp" / "jobs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_SCRIPTS = {
  "multi-prober": SCRIPTS_DIR / "MultiProber",
  "manual-prober": SCRIPTS_DIR / "ManualProber",
  "surrogate-model": SCRIPTS_DIR / "SurrogateModel",
  "side-gate-effect": SCRIPTS_DIR / "SideGateEffect",
}

app = FastAPI(title="CSV Analysis Server")
app.add_middleware(
  CORSMiddleware,
  allow_origins=[
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3005",
    "http://127.0.0.1:3005",
  ],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
  expose_headers=["Content-Disposition", "Content-Type"],
)

_MODULE_LOAD_LOCK = threading.Lock()
_LOADED_MODULES: dict[str, ModuleType] = {}
_LOADED_MODULE_MTIMES: dict[str, float] = {}
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def _public_job(job: dict) -> dict:
  artifacts = []
  for artifact in job.get("artifacts", []):
    artifacts.append(
      {
        "artifact_id": artifact["artifact_id"],
        "name": artifact["name"],
        "kind": artifact["kind"],
        "content_type": artifact["content_type"],
        "download_url": f"/jobs/{job['job_id']}/artifacts/{artifact['artifact_id']}",
      }
    )
  return {
    "job_id": job["job_id"],
    "analysis_id": job["analysis_id"],
    "subtool_id": job["subtool_id"],
    "status": job["status"],
    "progress": job["progress"],
    "epoch": job.get("epoch"),
    "total_epoch": job.get("total_epoch"),
    "metrics": job.get("metrics", {}),
    "error": job.get("error"),
    "artifacts": artifacts,
    "created_at": job.get("created_at"),
    "updated_at": job.get("updated_at"),
  }


def _append_job_event(job: dict, event_type: str) -> None:
  seq = job["event_seq"] + 1
  job["event_seq"] = seq
  job["events"].append(
    {
      "seq": seq,
      "payload": {
        "type": event_type,
        "job": _public_job(job),
      },
    }
  )


def _update_job(job_id: str, event_type: str, **patch) -> None:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      return
    for key, value in patch.items():
      job[key] = value
    job["updated_at"] = time.time()
    _append_job_event(job, event_type)


def _register_job_artifacts(job_id: str, artifacts: list[dict]) -> None:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      return
    normalized = []
    for idx, artifact in enumerate(artifacts):
      path = Path(artifact["path"]).resolve()
      normalized.append(
        {
          "artifact_id": artifact.get("artifact_id", f"artifact-{idx}"),
          "name": artifact.get("name", path.name),
          "kind": artifact.get("kind", "binary"),
          "content_type": artifact.get("content_type", "application/octet-stream"),
          "path": str(path),
        }
      )
    job["artifacts"] = normalized
    job["updated_at"] = time.time()
    _append_job_event(job, "artifact_ready")


def _is_job_cancel_requested(job_id: str) -> bool:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      return True
    return bool(job.get("cancel_requested", False))


def _load_analysis_module(script_dir: Path) -> ModuleType:
  cache_key = str(script_dir.resolve())
  main_path = script_dir / "main.py"
  current_mtime = main_path.stat().st_mtime if main_path.exists() else -1.0
  cached = _LOADED_MODULES.get(cache_key)
  cached_mtime = _LOADED_MODULE_MTIMES.get(cache_key)
  if cached is not None and cached_mtime == current_mtime:
    return cached

  with _MODULE_LOAD_LOCK:
    cached = _LOADED_MODULES.get(cache_key)
    cached_mtime = _LOADED_MODULE_MTIMES.get(cache_key)
    if cached is not None and cached_mtime == current_mtime:
      return cached

  # Each analyzer reuses generic module names (`config`, `src`).
  # Clear previous imports to avoid cross-analyzer contamination.
    for module_name in list(sys.modules.keys()):
      if module_name == "config" or module_name.startswith("config."):
        sys.modules.pop(module_name, None)
      if module_name == "src" or module_name.startswith("src."):
        sys.modules.pop(module_name, None)

    if not main_path.exists():
      raise RuntimeError(f"Missing script entrypoint: {main_path}")

    module_name = f"analysis_{script_dir.name.lower()}"
    spec = importlib.util.spec_from_file_location(module_name, main_path)
    if spec is None or spec.loader is None:
      raise RuntimeError(f"Failed to load module spec: {main_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LOADED_MODULES[cache_key] = module
    _LOADED_MODULE_MTIMES[cache_key] = current_mtime
    return module


async def _save_upload(upload: UploadFile) -> Path:
  suffix = Path(upload.filename or "input.csv").suffix or ".csv"
  path = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
  path.write_bytes(await upload.read())
  return path


def _is_numeric_series(series: pd.Series) -> bool:
  converted = pd.to_numeric(series, errors="coerce")
  # 元が値ありなのに変換できないセルを型不一致とみなす
  invalid_mask = series.notna() & converted.isna()
  return not invalid_mask.any()


def _validate_csv_for_analysis(analysis_id: str, csv_path: Path, rules: dict) -> None:
  try:
    df = pd.read_csv(csv_path)
  except ParserError:
    # Some analyzers normalize raw instrument CSVs in formatter.py.
    # Skip pre-validation here and delegate parsing/normalization to each analyzer.
    return
  except Exception as exc:
    raise HTTPException(
      status_code=400,
      detail=f"CSVの読み込みに失敗しました。UTF-8形式のCSVか確認してください。詳細: {exc}",
    ) from exc

  if rules.get("defer_to_formatter"):
    return

  errors: list[str] = []
  required_columns: list[str] = rules.get("required_columns", [])
  numeric_columns: list[str] = rules.get("numeric_columns", [])
  required_any_columns: list[list[str]] = rules.get("required_any_columns", [])

  missing = [col for col in required_columns if col not in df.columns]
  for col in missing:
    errors.append(f"必須列 `{col}` がありません。CSVヘッダーに `{col}` を追加してください。")

  for candidates in required_any_columns:
    if not any(col in df.columns for col in candidates):
      joined = " / ".join(f"`{col}`" for col in candidates)
      errors.append(f"次のいずれかの列が必要です: {joined}。この中から1列以上を追加してください。")

  for col in numeric_columns:
    if col in df.columns and not _is_numeric_series(df[col]):
      errors.append(
        f"列 `{col}` のデータ型が不正です。数値のみ（例: 1.23, -0.5）に修正してください。"
      )

  if errors:
    raise HTTPException(
      status_code=400,
      detail={
        "message": "CSVの形式が解析要件を満たしていません。以下を修正してください。",
        "analysis_id": analysis_id,
        "fix_instructions": errors,
      },
    )


@app.get("/analyses")
def list_analyses() -> dict:
  analyses: list[dict] = []
  for analysis_id in sorted(ANALYSIS_SCRIPTS.keys()):
    script_dir = ANALYSIS_SCRIPTS[analysis_id]
    subtools: list[dict[str, str]] = []
    try:
      module = _load_analysis_module(script_dir)
      get_subtools = getattr(module, "get_subtools", None)
      if callable(get_subtools):
        subtools = get_subtools()
    except Exception:
      subtools = []
    analyses.append({"analysis_id": analysis_id, "subtools": subtools})
  return {"analyses": analyses}


@app.get("/config/{analysis_id}/{subtool_id}")
def get_config(analysis_id: str, subtool_id: str) -> dict:
  # `/config/surrogate-model-test/{subtool_id}` can be matched by this dynamic route
  # first depending on route resolution order, so handle it explicitly.
  if analysis_id == "surrogate-model-test":
    return get_surrogate_test_config(subtool_id)

  script_dir = ANALYSIS_SCRIPTS.get(analysis_id)
  if script_dir is None:
    raise HTTPException(status_code=404, detail=f"Unknown analysis id: {analysis_id}")

  try:
    module = _load_analysis_module(script_dir)
    get_config_spec = getattr(module, "get_config_spec", None)
    if not callable(get_config_spec):
      return {"analysis_id": analysis_id, "subtool_id": subtool_id, "fields": []}
    return get_config_spec(subtool_id)
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/config/surrogate-model-test/{subtool_id}")
def get_surrogate_test_config(subtool_id: str) -> dict:
  script_dir = ANALYSIS_SCRIPTS.get("surrogate-model")
  if script_dir is None:
    raise HTTPException(status_code=404, detail="Unknown analysis id: surrogate-model")
  try:
    module = _load_analysis_module(script_dir)
    get_test_config_spec = getattr(module, "get_test_config_spec", None)
    if callable(get_test_config_spec):
      return get_test_config_spec(subtool_id)
    get_config_spec = getattr(module, "get_config_spec", None)
    if callable(get_config_spec):
      return get_config_spec(subtool_id)
    return {"analysis_id": "surrogate-model", "subtool_id": subtool_id, "fields": []}
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(status_code=500, detail=str(exc)) from exc


def _run_surrogate_job(
  job_id: str,
  module: ModuleType,
  upload_path: Path,
  subtool_id: str,
  config_overrides: dict,
  artifact_dir: Path,
) -> None:
  try:
    run_training_job = getattr(module, "run_training_job", None)
    if not callable(run_training_job):
      raise RuntimeError("run_training_job が未定義です。")

    _update_job(job_id, "job_started", status="running", progress=1)

    def _on_progress(payload: dict) -> None:
      _update_job(
        job_id,
        "epoch_end",
        progress=int(payload.get("progress", 0)),
        epoch=payload.get("epoch"),
        total_epoch=payload.get("total_epoch"),
        metrics={
          "train_loss": payload.get("train_loss"),
          "val_loss": payload.get("val_loss"),
          "mse": payload.get("mse"),
          "eta_sec": payload.get("eta_sec"),
        },
      )

    result = run_training_job(
      upload_path,
      subtool_id,
      config_overrides,
      artifact_dir=artifact_dir,
      progress_callback=_on_progress,
      should_cancel=lambda: _is_job_cancel_requested(job_id),
    )
    artifacts = result.get("artifacts", [])
    metrics = result.get("metrics", {})
    _register_job_artifacts(job_id, artifacts)
    _update_job(
      job_id,
      "job_succeeded",
      status="succeeded",
      progress=100,
      metrics=metrics,
    )
  except RuntimeError as exc:
    if str(exc) == "__JOB_CANCELED__":
      _update_job(job_id, "job_canceled", status="canceled", error="ユーザーが解析を中断しました。")
      return
    _update_job(job_id, "job_failed", status="failed", error=str(exc))
  except Exception as exc:
    _update_job(job_id, "job_failed", status="failed", error=str(exc))
  finally:
    upload_path.unlink(missing_ok=True)


def _run_surrogate_test_job(
  job_id: str,
  module: ModuleType,
  csv_path: Path,
  model_path: Path,
  subtool_id: str,
  config_overrides: dict,
  artifact_dir: Path,
) -> None:
  try:
    run_testing_job = getattr(module, "run_testing_job", None)
    if not callable(run_testing_job):
      raise RuntimeError("run_testing_job が未定義です。")

    _update_job(job_id, "job_started", status="running", progress=1)

    def _on_progress(payload: dict) -> None:
      _update_job(
        job_id,
        "epoch_end",
        progress=int(payload.get("progress", 0)),
        epoch=payload.get("epoch"),
        total_epoch=payload.get("total_epoch"),
        metrics={
          "mse": payload.get("mse"),
        },
      )

    result = run_testing_job(
      csv_path,
      model_path,
      subtool_id,
      config_overrides,
      artifact_dir=artifact_dir,
      progress_callback=_on_progress,
      should_cancel=lambda: _is_job_cancel_requested(job_id),
    )
    artifacts = result.get("artifacts", [])
    metrics = result.get("metrics", {})
    _register_job_artifacts(job_id, artifacts)
    _update_job(
      job_id,
      "job_succeeded",
      status="succeeded",
      progress=100,
      metrics=metrics,
    )
  except RuntimeError as exc:
    if str(exc) == "__JOB_CANCELED__":
      _update_job(job_id, "job_canceled", status="canceled", error="ユーザーが解析を中断しました。")
      return
    _update_job(job_id, "job_failed", status="failed", error=str(exc))
  except Exception as exc:
    _update_job(job_id, "job_failed", status="failed", error=str(exc))
  finally:
    csv_path.unlink(missing_ok=True)
    model_path.unlink(missing_ok=True)


@app.post("/jobs/surrogate-model/{subtool_id}")
async def create_surrogate_job(
  subtool_id: str,
  file: UploadFile = File(...),
  config: str = Form(default="{}"),
) -> dict:
  analysis_id = "surrogate-model"
  script_dir = ANALYSIS_SCRIPTS.get(analysis_id)
  if script_dir is None:
    raise HTTPException(status_code=404, detail=f"Unknown analysis id: {analysis_id}")

  filename = file.filename or ""
  if not filename.lower().endswith(".csv"):
    raise HTTPException(status_code=400, detail="Only CSV files are supported.")

  try:
    config_overrides = json.loads(config) if config else {}
    if not isinstance(config_overrides, dict):
      raise ValueError("config must be a JSON object.")
  except Exception as exc:
    raise HTTPException(
      status_code=400,
      detail="configパラメータはJSONオブジェクト文字列で指定してください。",
    ) from exc

  upload_path = await _save_upload(file)
  try:
    module = _load_analysis_module(script_dir)
    get_csv_validation_rules = getattr(module, "get_csv_validation_rules", None)
    rules = {}
    if callable(get_csv_validation_rules):
      rules = get_csv_validation_rules(subtool_id, config_overrides)
    _validate_csv_for_analysis(analysis_id, upload_path, rules)
  except Exception:
    upload_path.unlink(missing_ok=True)
    raise

  job_id = uuid4().hex
  artifact_dir = JOBS_DIR / job_id / "artifacts"
  artifact_dir.mkdir(parents=True, exist_ok=True)

  now = time.time()
  with _JOBS_LOCK:
    _JOBS[job_id] = {
      "job_id": job_id,
      "analysis_id": analysis_id,
      "subtool_id": subtool_id,
      "status": "queued",
      "progress": 0,
      "epoch": None,
      "total_epoch": None,
      "metrics": {},
      "error": None,
      "events": [],
      "event_seq": 0,
      "artifacts": [],
      "created_at": now,
      "updated_at": now,
      "cancel_requested": False,
    }
    _append_job_event(_JOBS[job_id], "job_queued")

  worker = threading.Thread(
    target=_run_surrogate_job,
    args=(job_id, module, upload_path, subtool_id, config_overrides, artifact_dir),
    daemon=True,
  )
  worker.start()

  with _JOBS_LOCK:
    snapshot = _public_job(_JOBS[job_id])
  return snapshot


@app.post("/jobs/surrogate-model/test/{subtool_id}")
async def create_surrogate_test_job(
  subtool_id: str,
  file: UploadFile = File(...),
  model_file: UploadFile = File(...),
  config: str = Form(default="{}"),
) -> dict:
  analysis_id = "surrogate-model"
  script_dir = ANALYSIS_SCRIPTS.get(analysis_id)
  if script_dir is None:
    raise HTTPException(status_code=404, detail=f"Unknown analysis id: {analysis_id}")

  if not (file.filename or "").lower().endswith(".csv"):
    raise HTTPException(status_code=400, detail="CSVファイルを指定してください。")
  if not (model_file.filename or "").lower().endswith(".pt"):
    raise HTTPException(status_code=400, detail="モデルファイル(.pt)を指定してください。")

  try:
    config_overrides = json.loads(config) if config else {}
    if not isinstance(config_overrides, dict):
      raise ValueError("config must be a JSON object.")
  except Exception as exc:
    raise HTTPException(
      status_code=400,
      detail="configパラメータはJSONオブジェクト文字列で指定してください。",
    ) from exc

  csv_path = await _save_upload(file)
  pt_path = await _save_upload(model_file)
  try:
    module = _load_analysis_module(script_dir)
    get_test_csv_validation_rules = getattr(module, "get_test_csv_validation_rules", None)
    rules = {}
    if callable(get_test_csv_validation_rules):
      rules = get_test_csv_validation_rules(subtool_id, config_overrides)
    else:
      get_csv_validation_rules = getattr(module, "get_csv_validation_rules", None)
      if callable(get_csv_validation_rules):
        rules = get_csv_validation_rules(subtool_id, config_overrides)
    _validate_csv_for_analysis(analysis_id, csv_path, rules)
  except Exception:
    csv_path.unlink(missing_ok=True)
    pt_path.unlink(missing_ok=True)
    raise

  job_id = uuid4().hex
  artifact_dir = JOBS_DIR / job_id / "artifacts"
  artifact_dir.mkdir(parents=True, exist_ok=True)

  now = time.time()
  with _JOBS_LOCK:
    _JOBS[job_id] = {
      "job_id": job_id,
      "analysis_id": analysis_id,
      "subtool_id": subtool_id,
      "status": "queued",
      "progress": 0,
      "epoch": None,
      "total_epoch": None,
      "metrics": {},
      "error": None,
      "events": [],
      "event_seq": 0,
      "artifacts": [],
      "created_at": now,
      "updated_at": now,
      "cancel_requested": False,
    }
    _append_job_event(_JOBS[job_id], "job_queued")

  worker = threading.Thread(
    target=_run_surrogate_test_job,
    args=(job_id, module, csv_path, pt_path, subtool_id, config_overrides, artifact_dir),
    daemon=True,
  )
  worker.start()

  with _JOBS_LOCK:
    snapshot = _public_job(_JOBS[job_id])
  return snapshot


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      raise HTTPException(status_code=404, detail=f"Unknown job id: {job_id}")
    return _public_job(job)


@app.get("/jobs/{job_id}/events")
def stream_job_events(job_id: str, last_seq: int = Query(default=0)) -> StreamingResponse:
  with _JOBS_LOCK:
    if job_id not in _JOBS:
      raise HTTPException(status_code=404, detail=f"Unknown job id: {job_id}")

  def _event_stream():
    seq = last_seq
    while True:
      pending: list[dict] = []
      terminal = False
      with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
          terminal = True
        else:
          pending = [event for event in job["events"] if event["seq"] > seq]
          terminal = job["status"] in {"succeeded", "failed", "canceled"}

      if pending:
        for event in pending:
          seq = max(seq, event["seq"])
          payload = json.dumps(event["payload"], ensure_ascii=False)
          yield f"data: {payload}\n\n"
      elif terminal:
        break
      else:
        yield ": keep-alive\n\n"
        time.sleep(1.0)

  return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      raise HTTPException(status_code=404, detail=f"Unknown job id: {job_id}")
    if job["status"] in {"succeeded", "failed", "canceled"}:
      return _public_job(job)
    job["cancel_requested"] = True
    job["updated_at"] = time.time()
    _append_job_event(job, "job_cancel_requested")
    return _public_job(job)


@app.get("/jobs/{job_id}/artifacts/{artifact_id}")
def download_job_artifact(job_id: str, artifact_id: str) -> FileResponse:
  with _JOBS_LOCK:
    job = _JOBS.get(job_id)
    if job is None:
      raise HTTPException(status_code=404, detail=f"Unknown job id: {job_id}")
    artifact = next((a for a in job["artifacts"] if a["artifact_id"] == artifact_id), None)
    if artifact is None:
      raise HTTPException(status_code=404, detail=f"Unknown artifact id: {artifact_id}")
    artifact_path = Path(artifact["path"]).resolve()
    artifact_name = artifact["name"]
    media_type = artifact["content_type"]

  if not artifact_path.exists():
    raise HTTPException(status_code=404, detail="Artifact file no longer exists.")
  return FileResponse(artifact_path, media_type=media_type, filename=artifact_name)


@app.post("/analyze/{analysis_id}/{subtool_id}")
async def analyze(
  analysis_id: str,
  subtool_id: str,
  file: UploadFile = File(...),
  config: str = Form(default="{}"),
  output_mode: OutputMode = Query(default=OutputMode.BASE64),
) -> Response:
  script_dir = ANALYSIS_SCRIPTS.get(analysis_id)
  if script_dir is None:
    raise HTTPException(status_code=404, detail=f"Unknown analysis id: {analysis_id}")

  filename = file.filename or ""
  if not filename.lower().endswith(".csv"):
    raise HTTPException(status_code=400, detail="Only CSV files are supported.")

  try:
    config_overrides = json.loads(config) if config else {}
    if not isinstance(config_overrides, dict):
      raise ValueError("config must be a JSON object.")
  except Exception as exc:
    raise HTTPException(
      status_code=400,
      detail="configパラメータはJSONオブジェクト文字列で指定してください。",
    ) from exc

  upload_path = await _save_upload(file)
  try:
    module = _load_analysis_module(script_dir)
    get_csv_validation_rules = getattr(module, "get_csv_validation_rules", None)
    run_analysis = getattr(module, "run_analysis", None)
    if not callable(run_analysis):
      raise HTTPException(status_code=500, detail="run_analysis が未定義です。")

    rules = {}
    if callable(get_csv_validation_rules):
      rules = get_csv_validation_rules(subtool_id, config_overrides)
    _validate_csv_for_analysis(analysis_id, upload_path, rules)

    png_paths = [Path(p).resolve() for p in run_analysis(upload_path, subtool_id, config_overrides)]
    png_paths = [p for p in png_paths if p.exists() and p.suffix.lower() == ".png"]
    if not png_paths:
      raise HTTPException(status_code=500, detail="No PNG output was generated.")

    if output_mode == OutputMode.BASE64:
      return JSONResponse(
        {
          "analysis": analysis_id,
          "output_mode": output_mode.value,
          "images": pngs_as_base64(png_paths),
        }
      )

    image_bytes, image_name = first_png_as_binary(png_paths)
    return Response(
      content=image_bytes,
      media_type="image/png",
      headers={"Content-Disposition": f'inline; filename="{image_name}"'},
    )
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(status_code=500, detail=str(exc)) from exc
  finally:
    upload_path.unlink(missing_ok=True)
