"""攝影機選擇工具 — 可獨立執行以變更攝影機設定"""

import contextlib
import json
import os
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import cv2


@contextlib.contextmanager
def _quiet_stderr():
    """暫時把 C 層 stderr fd 導向 NUL，壓制 DSHOW 探測時的 WARN 訊息。"""
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)


from capture_ocr import load_config


def save_config(cfg: dict) -> None:
    (Path(_HERE) / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_camera_list(cameras: list[tuple[int, str]]) -> None:
    """將檢測到的所有攝影機列表保存到 config.json"""
    cfg = load_config()
    cfg["available_cameras"] = [{"index": idx, "name": name} for idx, name in cameras]
    save_config(cfg)

try:
    import wmi as _wmi  # type: ignore[import-untyped]
    _WMI_OK = True
except Exception:
    _WMI_OK = False


def _get_camera_names() -> list[str]:
    """透過 WMI 取得系統攝影機裝置名稱（不排序，保留系統原生枚舉順序）。"""
    if not _WMI_OK:
        return []
    try:
        w = _wmi.WMI()
        devices = w.Win32_PnPEntity(PNPClass='Camera', ConfigManagerErrorCode=0)
        return [d.Name for d in devices if d.Name]
    except Exception:
        return []


def _list_cameras() -> list[tuple[int, str]]:
    """使用 cv2.CAP_DSHOW 探測有效攝影機索引，與 _FrameGrabber 邏輯一致。"""
    names = _get_camera_names()
    active_cams: list[tuple[int, str]] = []

    with _quiet_stderr():
        for idx in range(5):
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    name = names[len(active_cams)] if len(active_cams) < len(names) else f"攝影機 {idx}"
                    active_cams.append((idx, name))
                    cap.release()
            except Exception:
                pass

    return active_cams


def run_setup(cfg: dict) -> dict:
    """互動式攝影機選擇（含即時預覽），回傳寫入 camera_index 後的 cfg。"""
    print("[系統] 正在偵測系統攝影機，請稍候...", flush=True)
    cameras = _list_cameras()

    if not cameras:
        print("[攝影機設定] 找不到任何攝影機，無攝影機紀錄")
        cfg["camera_index"] = None
        cfg["available_cameras"] = []
        save_config(cfg)
        return cfg

    current = cfg.get("camera_index")
    pos = 0
    if current is not None:
        pos = next((i for i, (idx, _) in enumerate(cameras) if idx == current), 0)

    print("\n" + "="*48)
    print(" 攝影機設定")
    print("="*48)
    print("  [操作說明] 按 Q 切換攝影機，按 Enter 確認")
    print("="*48)
    print("[系統] 當前所有攝影機...")
    for cam_idx, cam_name in cameras:
        print(f"   [{cam_idx}] {cam_name}")
    print("="*48)

    # 預先開啟所有攝影機，切換時不需重新初始化 DSHOW
    print("[系統] 預開攝影機中...", flush=True)
    caps: dict[int, cv2.VideoCapture] = {}
    for cam_idx, _ in cameras:
        with _quiet_stderr():
            c = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  645)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 560)
            c.set(cv2.CAP_PROP_BUFFERSIZE,   1)
            caps[cam_idx] = c
        else:
            c.release()

    import msvcrt
    import numpy as np

    _WIN = "Camera Selection"
    cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_WIN, 645, 560)
    cv2.setWindowProperty(_WIN, cv2.WND_PROP_TOPMOST, 1)

    while True:
        idx, name = cameras[pos]
        cap = caps.get(idx)
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            disp = frame.copy() if ret else np.zeros((560, 645, 3), dtype=np.uint8)
        else:
            ret = False
            disp = np.zeros((560, 645, 3), dtype=np.uint8)

        if not ret:
            cv2.putText(disp, "No signal", (220, 275),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2, cv2.LINE_AA)

        # 在圖片頂部顯示所有攝影機列表
        cv2.putText(disp, "[當前所有攝影機]", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1, cv2.LINE_AA)
        for i, (cam_idx, cam_name) in enumerate(cameras):
            marker = "►" if cam_idx == idx else " "
            text = f"{marker} [{cam_idx}] {cam_name}"
            y_pos = 45 + i * 17
            color = (0, 255, 0) if cam_idx == idx else (100, 100, 100)
            cv2.putText(disp, text, (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        # 在圖片底部顯示確認信息和操作提示
        cv2.putText(disp, f"[確認使用] ► [{idx}] {name}", (10, 535),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(disp, "Q: switch   Enter: confirm", (10, 555),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(_WIN, disp)

        # 同時偵測 OpenCV 視窗焦點 與 終端機 的按鍵
        cv_key = cv2.waitKey(1) & 0xFF
        term_key: bytes | None = msvcrt.getch() if msvcrt.kbhit() else None

        if cv_key in (ord('q'), ord('Q')) or term_key in (b'q', b'Q'):
            pos = (pos + 1) % len(cameras)
            print(f"\r  ► [{cameras[pos][0]}] {cameras[pos][1]}" + " "*20, end="", flush=True)
        elif cv_key in (13, 10) or term_key in (b'\r', b'\n'):
            break

    cv2.destroyWindow(_WIN)
    for c in caps.values():
        c.release()

    cfg["camera_index"] = cameras[pos][0]
    cfg["available_cameras"] = [{"index": idx, "name": name} for idx, name in cameras]
    print(f"[設定完成] 已確認使用攝影機：[{cameras[pos][0]}] {cameras[pos][1]}\n")
    return cfg


if __name__ == "__main__":
    cfg = load_config()
    cfg = run_setup(cfg)
    save_config(cfg)
    input("設定已儲存，按 Enter 關閉...")
