"""FastAPI 伺服器 — 直接 import capture_ocr，模型啟動時預載一次"""

import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
import cv2
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse, JSONResponse, Response

logging.basicConfig(
    filename=os.path.join(os.path.dirname(__file__), "ocr_server.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# frozen exe (PyInstaller) 需要呼叫 freeze_support 才能正確產生子進程
if getattr(sys, "frozen", False):
    multiprocessing.freeze_support()

# 確保 capture_ocr.py 與 config_manager.py 在 import 路徑中
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 若非 frozen exe，確保使用虛擬環境的 Python
# 只有在目前 Python 缺少 OCR 套件時才切換到 .venv，
# 避免套件裝在系統 Python 卻被強制導向空白的 .venv
if not getattr(sys, "frozen", False):
    _venv_python = os.path.join(_HERE, ".venv", "Scripts", "python.exe")
    if (os.path.exists(_venv_python)
            and os.path.abspath(sys.executable).lower()
            != os.path.abspath(_venv_python).lower()):
        import importlib.util as _ilu
        _OCR_PKGS = ("easyocr", "torch", "doctr", "transformers")
        if not all(_ilu.find_spec(p) for p in _OCR_PKGS):
            import subprocess as _sp
            sys.exit(_sp.run([_venv_python] + sys.argv).returncode)

import capture_ocr  # noqa: E402
from capture_ocr import load_config  # noqa: E402

_models_ready = False
_models_error: str = ""
_server_port: int = 8000

_cached_result: "dict | None" = None
_result_lock  = threading.Lock()
_reset_detect = threading.Event()  # 通知自動偵測迴圈重置狀態
_camera_generation = 0              # 每次切換攝影機時遞增，避免舊掃描結果覆蓋新攝影機資料
_is_recognizing = False             # 辨識進行中旗標

# 啟動時讀取攝影機清單，供 Swagger 下拉選單使用
_startup_cfg = load_config()
_cam_list = _startup_cfg.get("available_cameras", [])
_cam_label_to_idx: dict[str, int] = {f"[{c['index']}] {c['name']}": c["index"] for c in _cam_list}
_cam_enum_names: list[str] = list(_cam_label_to_idx.keys()) or [str(_startup_cfg.get("camera_index", 0))]


# ── 工具函式 ────────────────────────────────────────────────────────────

def _find_port(start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Port {start}~{start+19} 均被占用，無法啟動")


def _check_models_present() -> tuple[bool, list[str]]:
    models_dir = Path(_HERE) / "models"
    missing: list[str] = []
    easyocr_dir = models_dir / "easyocr"
    if not easyocr_dir.exists() or not any(easyocr_dir.iterdir()):
        missing.append("EasyOCR")
    doctr_models = models_dir / "doctr" / "models"
    if not doctr_models.exists() or not any(doctr_models.glob("crnn_vgg16*")):
        missing.append("DocTR")
    trocr_dir = models_dir / "trocr"
    if not trocr_dir.exists() or not any(trocr_dir.rglob("model.safetensors")):
        missing.append("TrOCR")
    surya_dir = models_dir / "surya" / "text_recognition" / "2025_09_23"
    if not surya_dir.exists() or not any(surya_dir.iterdir()):
        missing.append("Surya")
    return len(missing) == 0, missing


# ── FastAPI 應用 ────────────────────────────────────────────────────────

_CHECK_INTERVAL = 0.3   # 瓶子偵測間隔（秒）
_DEBOUNCE       = 0.5   # 瓶子進入後延遲辨識（秒）


def _auto_detect_loop():
    global _cached_result
    try:
        prev_has_bottle   = False
        bottle_trigger_at = time.time()  # 啟動時需等完整 DEBOUNCE 才能觸發第一次掃描
        _cam_warned       = False
        _local_generation = 0            # 本地記錄攝影機切換版號
        print("[自動偵測] 啟動", flush=True)

        while True:
            time.sleep(_CHECK_INTERVAL)

            # 收到重置訊號（切換攝影機）
            if _reset_detect.is_set():
                _reset_detect.clear()
                prev_has_bottle   = False
                bottle_trigger_at = time.time()
                _local_generation = _camera_generation
                cfg = capture_ocr.load_config()
                print(f"[自動偵測] 切換至攝影機 index={cfg.get('camera_index')}", flush=True)

            ok, frame = capture_ocr._get_grabber().get_latest()
            if not ok or frame is None:
                if not _cam_warned:
                    print("[自動偵測] 找不到攝影機，持續重試...", flush=True)
                    _cam_warned = True
                continue
            _cam_warned = False

            red_ratio  = capture_ocr.get_red_dark_ratio(frame)
            has_bottle = red_ratio < capture_ocr.CHECK_RED_RATIO


            if has_bottle != prev_has_bottle:
                if not has_bottle:
                    print("無瓶子", flush=True)
                    with _result_lock:
                        _cached_result = None
                if has_bottle:
                    bottle_trigger_at = time.time()
                prev_has_bottle = has_bottle

            if has_bottle and time.time() - bottle_trigger_at >= _DEBOUNCE:
                bottle_trigger_at = time.time() + 9999  # 防止掃描中重複觸發
                print("辨識中...", flush=True)
                global _is_recognizing
                _is_recognizing = True
                _t0 = time.time()
                try:
                    result = capture_ocr.scan_once_result()
                finally:
                    _is_recognizing = False
                elapsed = time.time() - _t0

                # 掃描結束後再次確認瓶子是否仍在
                _ok_now, _frame_now = capture_ocr._get_grabber().get_latest()
                _still_bottle = (
                    _ok_now and _frame_now is not None
                    and capture_ocr.get_red_dark_ratio(_frame_now) < capture_ocr.CHECK_RED_RATIO
                )
                if not _still_bottle:
                    print("無瓶子", flush=True)
                    prev_has_bottle = False
                    with _result_lock:
                        _cached_result = None
                    continue

                status = result["status"]
                if status == -1:
                    # 掃描執行期間瓶子移走（時間差），視為無瓶子
                    print("無瓶子", flush=True)
                    prev_has_bottle = False
                    with _result_lock:
                        _cached_result = None
                    continue
                elif status == 1:
                    labels_str = "  ".join(f"{k}: {v}" for k, v in result["results"].items())
                    print("[最終結果]", flush=True)
                    print(f"{labels_str} (總耗時: {elapsed:.1f}s)", flush=True)
                    bottle_trigger_at = time.time() + 9999  # 成功：等瓶子移走再掃
                elif status == 0:
                    print("培養瓶裝反了", flush=True)
                    bottle_trigger_at = time.time() + 3.0   # 裝反：3 秒後重試
                elif status == -5:
                    print(f"No Batch Number  ({elapsed:.1f}s)", flush=True)
                    bottle_trigger_at = time.time() + 2.0   # 無批號：2 秒後重試
                else:
                    # -2 攝影機錯誤、-3 驗證失敗、-4 引擎例外
                    print(f"{result.get('message', 'Error')}  ({elapsed:.1f}s)", flush=True)
                    bottle_trigger_at = time.time() + 2.0
                print("=" * 30, flush=True)
                with _result_lock:
                    if _local_generation == _camera_generation:
                        _cached_result = result
    except Exception:
        traceback.print_exc()
        print("[自動偵測] 執行緒異常退出", flush=True)


def _preload():
    global _models_ready, _models_error
    try:
        print("[INFO] 模型載入中，請稍候...", flush=True)
        capture_ocr._get_grabber()
        capture_ocr.get_pipeline()
        _models_ready = True
        threading.Thread(target=_auto_detect_loop, daemon=True, name="auto-detect").start()
        print("=" * 48, flush=True)
        print("  OCR API Server v1.0", flush=True)
        print("=" * 48, flush=True)
        print(f"  伺服器：http://0.0.0.0:{_server_port}", flush=True)
        print(f"  API 文件：http://localhost:{_server_port}/docs", flush=True)
        print("  關閉此視窗即可停止伺服器", flush=True)
        print("=" * 48, flush=True)
    except Exception:
        _models_error = traceback.format_exc()
        print(f"[ERROR] OCR 模型預載失敗：\n{_models_error}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_preload, daemon=True, name="preload").start()
    yield


app = FastAPI(title="OCR API", version="2.2.0", lifespan=lifespan)


def _custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    schema.get("components", {}).get("schemas", {}).pop("HTTPValidationError", None)
    schema.get("components", {}).get("schemas", {}).pop("ValidationError", None)
    for path in schema.get("paths", {}).values():
        for method in path.values():
            method.get("responses", {}).pop("422", None)
    app.openapi_schema = schema
    return schema

app.openapi = _custom_openapi


@app.get("/health")
def health():
    return {
        "status": 1,
        "models_ready": _models_ready,
        "models_error": _models_error,
    }


@app.post("/scan")
def scan():
    """
    取得最新一次辨識結果（瓶子存在時每次呼叫都回傳）。

    回傳格式：
      {"status": 2,  "message": "辨識中"}         ← OCR 辨識進行中
      {"status": 1,  "results": {"MFG": "...", "LOT": "...", ...}}
      {"status": 0,  "message": "培養瓶裝反了"}
      {"status": -1, "message": "No Bottle"}  ← 無瓶子（_cached_result 為 None 時）
      {"status": -2, "message": "錯誤訊息"}
      {"status": -3, "message": "Recognition Error"}
      {"status": -4, "message": "Unrecognizable"}
    """

    if not _models_ready:
        if _models_error:
            return JSONResponse(
                status_code=500,
                content={"status": -2, "message": f"模型載入失敗：{_models_error}"},
            )
        return JSONResponse(
            status_code=503,
            content={"status": -2, "message": "OCR 模型仍在載入中，請稍後"},
        )

    if _is_recognizing:
        return {"status": 2, "message": "辨識中"}

    with _result_lock:
        if _cached_result is None:
            return {"status": -1, "message": "No Bottle"}
        return _cached_result


def _render_jpeg() -> Response:
    """擷取當前畫面並回傳標注後的 JPEG Response。"""
    ok, frame = capture_ocr._get_grabber().get_latest()
    if not ok or frame is None:
        return JSONResponse(status_code=503, content={"message": "攝影機無畫面"})

    has_bottle = capture_ocr.get_red_dark_ratio(frame) < capture_ocr.CHECK_RED_RATIO
    if not has_bottle:
        status, labels = "No bottle", None
    else:
        with _result_lock:
            result = _cached_result
        if result is None:
            status, labels = "Waiting...", None
        elif result["status"] == 1:
            labels = [f"{k}:{v}" for k, v in result["results"].items()]
            status = "OK"
        elif result["status"] == 0:
            status, labels = "Upside down!", None
        elif result["status"] in (-3, -4):
            status, labels = result.get("message", "Error"), None
        else:
            status, labels = result.get("message", "Error"), None

    annotated = capture_ocr._draw_overlay(frame, status, labels)
    ok2, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok2:
        return JSONResponse(status_code=500, content={"message": "圖片編碼失敗"})
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/preview", responses={200: {"content": {"image/jpeg": {}}}})
def preview(
    camera: "str | None" = Query(default=None, alias="camera setting", enum=_cam_enum_names),
):
    """回傳當前攝影機畫面（含 ROI 框與辨識結果標注）的 JPEG 圖片。?camera=裝置名稱 可切換攝影機。"""
    global _cached_result, _camera_generation

    if camera is not None:
        cam_idx = _cam_label_to_idx.get(camera, int(camera) if camera.isdigit() else 0)
        capture_ocr.switch_camera(cam_idx)
        with _result_lock:
            _camera_generation += 1
            _cached_result = None
        _reset_detect.set()
        # 等待新攝影機初始化（最多 5 秒）
        for _ in range(50):
            time.sleep(0.1)
            ok, frame = capture_ocr._get_grabber().get_latest()
            if ok and frame is not None:
                break

    return _render_jpeg()


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui(camera: "int | None" = Query(default=None)):
    """即時預覽頁面，含攝影機下拉選單與自動刷新畫面。"""
    global _cached_result, _camera_generation

    if camera is not None:
        capture_ocr.switch_camera(camera)
        with _result_lock:
            _camera_generation += 1
            _cached_result = None
        _reset_detect.set()
        for _ in range(50):
            time.sleep(0.1)
            ok, frame = capture_ocr._get_grabber().get_latest()
            if ok and frame is not None:
                break

    cfg = capture_ocr.load_config()
    available = cfg.get("available_cameras", [])
    current_idx = cfg.get("camera_index")

    options_html = ""
    for cam in available:
        selected = "selected" if cam["index"] == current_idx else ""
        options_html += f'<option value="{cam["index"]}" {selected}>[{cam["index"]}] {cam["name"]}</option>\n'
    if not options_html:
        options_html = f'<option value="{current_idx}" selected>[{current_idx}] Camera {current_idx}</option>\n'

    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
  <meta charset="UTF-8">
  <title>OCR Preview</title>
  <style>
    body {{ margin: 0; background: #111; color: #eee; font-family: sans-serif;
           display: flex; flex-direction: column; align-items: center; padding: 12px; }}
    select {{ font-size: 15px; padding: 6px 10px; border-radius: 6px;
              background: #222; color: #eee; border: 1px solid #555; margin-bottom: 10px; }}
    img {{ max-width: 100%; border-radius: 6px; }}
  </style>
</head>
<body>
  <select onchange="location.href='/ui?camera=' + this.value">
    {options_html}
  </select>
  <img id="feed" src="/preview" alt="preview">
  <script>
    setInterval(() => {{
      document.getElementById('feed').src = '/preview?t=' + Date.now();
    }}, 500);
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


# ── 主程式 ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        # 模型未下載時僅警告，不強制退出
        ok, missing = _check_models_present()
        if not ok:
            print(f"[警告] 以下模型尚未下載：{', '.join(missing)}")
            print("建議先執行 install.bat 下載模型（/scan 呼叫前需完成）")
            print()

        cfg = load_config()
        print()
        preferred_port: int = cfg.get("port", 8000)
        _server_port = _find_port(preferred_port)
        if _server_port != preferred_port:
            print(f"[警告] Port {preferred_port} 已被占用，改用 Port {_server_port}")

        uvicorn.run(app, host="0.0.0.0", port=_server_port, log_level="warning")

    except Exception as e:
        error_msg = traceback.format_exc()
        print(error_msg)
        logging.error(f"伺服器啟動失敗：\n{error_msg}")
