"""單次擷取影像並以四引擎辨識，將辨識用圖片存入 test/ 資料夾。

輸出（共四張）：
  easyOCR.jpg   — EasyOCR 收到的各行裁切塊（縱向拼接）
  DocTR.jpg     — DocTR 收到的各行裁切塊（縱向拼接）
  TrOCR.jpg     — TrOCR 收到的各行裁切塊（縱向拼接）
  Surya.jpg     — Surya 收到的各行裁切塊（縱向拼接）

執行方式：
    python ocr_test.py [camera_index]
    python ocr_test.py --debug          # 開啟 debug 模式
    python ocr_test.py 0 --debug
"""

import sys, io, ctypes
ctypes.windll.kernel32.SetConsoleOutputCP(65001)
ctypes.windll.kernel32.SetConsoleCP(65001)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
elif hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import contextlib
import logging
import os
import re
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

_HERE       = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
_MODELS_DIR = _HERE / "models"
_TEST_DIR   = _HERE / "test"

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision       # noqa: F401
import transformers      # noqa: F401
transformers.logging.set_verbosity_error()
import easyocr           # noqa: F401
import surya.recognition # noqa: F401

# ── 常數（與 capture_ocr.py 完全一致）─────────────────────────────────────

ROI               = (97,  67, 424, 371)
BLUE_ROI          = (84,  13, 427,  50)
RED_ROI           = (526,  8,  99, 102)
CHECK_BLUE_THRESH = 50
CHECK_BLUE_RATIO  = 0.50
CHECK_RED_THRESH  = 25
CHECK_RED_RATIO   = 0.45
BLOCK_BORDER      = 10
ROW_FORMATS       = ['digits_only', 'alphanumeric']
ROW_LABELS        = ['MFD', 'LOT']

# ── TrOCR 模型設定 ───────────────────────────────────────────────────────
TROCR_MODEL = "microsoft/trocr-small-printed"  # ← 可改 trocr-base-printed 提升準確率

CLAHE_CLIP  = 4.0   # CLAHE 對比強度：1.0~8.0，越高越強但易增噪
CLAHE_GRID  = 9     # CLAHE 分區大小（像素）

_CLAHE        = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_GRID, CLAHE_GRID))
_DIGIT_FIXES  = str.maketrans('OISBZ?', '015827')
MONTH_LETTERS = tuple('123456789ABC')


# ── 前處理 ─────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _quiet_stderr():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd   = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)


def crop_by_roi(image, rx, ry, rw, rh):
    ih, iw = image.shape[:2]
    x1, y1 = min(rx, iw), min(ry, ih)
    return image[y1:min(ry+rh, ih), x1:min(rx+rw, iw)]


# ── 偵測框合併 ─────────────────────────────────────────────────────────────

def merge_same_row_rects(rects, texts, cy_ratio=0.6):
    if not rects:
        return rects, texts
    items   = sorted(zip(rects, texts), key=lambda p: p[0][1] + p[0][3] / 2)
    groups  = []
    current = [items[0]]
    for item in items[1:]:
        x, y, w, h = item[0]
        cy  = y + h / 2
        gy1 = min(r[1]        for r, _ in current)
        gy2 = max(r[1] + r[3] for r, _ in current)
        if abs(cy - (gy1+gy2)/2) < max(gy2-gy1, h) * cy_ratio:
            current.append(item)
        else:
            groups.append(current)
            current = [item]
    groups.append(current)
    result_rects, result_texts = [], []
    for group in groups:
        group.sort(key=lambda p: p[0][0])
        xs  = [r[0]      for r, _ in group]
        ys  = [r[1]      for r, _ in group]
        x2s = [r[0]+r[2] for r, _ in group]
        y2s = [r[1]+r[3] for r, _ in group]
        result_rects.append((min(xs), min(ys), max(x2s)-min(xs), max(y2s)-min(ys)))
        result_texts.append(" ".join(t for _, t in group))
    pairs = sorted(zip(result_rects, result_texts), key=lambda p: (p[0][1], p[0][0]))
    return [p[0] for p in pairs], [p[1] for p in pairs]


# ── 格式化與投票 ───────────────────────────────────────────────────────────

def normalize_content(text, fmt):
    t       = re.sub(r'\s', '', text).upper()
    rest    = t[3:] if len(t) > 3 else ''
    content = rest[1:] if rest and rest[0] in '.:;,' else rest
    if fmt == 'digits_only':
        content = re.sub(r'[^0-9]', '', content.translate(_DIGIT_FIXES))
        return content[-8:] if len(content) > 8 else content
    return re.sub(r'[^A-Z0-9]', '', content)


def vote_chars(strings):
    if not strings:
        return ''
    result = []
    for i in range(max(len(s) for s in strings)):
        pool = [s[i] for s in strings if i < len(s)]
        result.append(Counter(pool).most_common(1)[0][0])
    return ''.join(result)


def _fix_mfd_content(content):
    d = re.sub(r'[^0-9]', '', content)[:8].ljust(8, '0')
    return d


def _mfd_to_lot_year(mfd_digits):
    try:
        return mfd_digits[2:4]
    except IndexError:
        return None


def _mfd_to_lot_month(mfd_digits):
    try:
        m = int(mfd_digits[4:6])
        if 1 <= m <= 9: return str(m)
        if m == 10: return 'A'
        if m == 11: return 'B'
        if m == 12: return 'C'
    except (ValueError, IndexError):
        pass
    return None


def _fix_lot_content(content, fallback_contents, mfd_year=None, mfd_month_char=None):
    c           = re.sub(r'[^A-Z0-9]', '', content).ljust(6, '0')[:6]
    yy, x, nnn = c[0:2], c[2], c[3:6]
    if mfd_year is not None:
        yy = mfd_year
    if mfd_month_char is not None:
        x = mfd_month_char
    elif x not in MONTH_LETTERS:
        for fb in fallback_contents:
            fb_c = re.sub(r'[^A-Z0-9]', '', fb)
            if len(fb_c) > 2 and fb_c[2] in MONTH_LETTERS:
                x = fb_c[2]
                break
    return yy + x + nnn


def apply_domain_rules(voted_contents, norm_per_row):
    result = list(voted_contents)
    if result:
        result[0] = _fix_mfd_content(result[0])
    if len(result) > 1 and len(norm_per_row) > 1:
        fallbacks      = list(norm_per_row[1])
        mfd_year       = _mfd_to_lot_year(result[0])
        mfd_month_char = _mfd_to_lot_month(result[0])
        result[1] = _fix_lot_content(result[1], fallbacks, mfd_year, mfd_month_char)
    return result


def _validate_final_results(labels):
    if len(labels) < len(ROW_LABELS):
        return False
    mfd = labels[0].split(':', 1)[1] if ':' in labels[0] else ''
    if not re.fullmatch(r'\d{8}', mfd):
        return False
    if not (1 <= int(mfd[4:6]) <= 12 and 1 <= int(mfd[6:8]) <= 31):
        return False
    lot = labels[1].split(':', 1)[1] if ':' in labels[1] else ''
    if not re.fullmatch(r'[0-9]{2}[1-9ABC][0-9]{3}', lot):
        return False
    return True


# ── 攝影機擷取 ─────────────────────────────────────────────────────────────

def capture_frame(camera_index=None):
    """從攝影機擷取單張畫面。"""
    import json as _json
    _cfg_path = _HERE / "config.json"
    _cfg_defaults = {"camera_index": None, "port": 8000, "debug": False}
    try:
        cfg = {**_cfg_defaults, **_json.loads(_cfg_path.read_text(encoding="utf-8"))} if _cfg_path.exists() else _cfg_defaults
    except Exception:
        cfg = _cfg_defaults
    idx = camera_index if camera_index is not None else cfg.get("camera_index", 0) or 0
    indices = [idx]
    if 0 not in indices:
        indices.append(0)

    for i in indices:
        with _quiet_stderr():
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  645)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 560)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        # 丟棄前幾幀讓自動曝光穩定
        for _ in range(5):
            cap.read()
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            if i != idx:
                print(f"[Camera] index {idx} 無法開啟，改用 index {i}", flush=True)
            return frame
    return None


# ── OCR 引擎（與 capture_ocr.py 完全相同的邏輯）──────────────────────────

# ── 模型預載 ──────────────────────────────────────────────────────────────

def load_easyocr(models_dir):
    logging.getLogger('easyocr').setLevel(logging.ERROR)
    return easyocr.Reader(
        ["en"], gpu=False, verbose=False,
        model_storage_directory=str(models_dir / "easyocr"),
    )

def load_doctr(models_dir):
    os.environ.setdefault("DOCTR_CACHE_DIR", str(models_dir / "doctr"))
    from doctr.models import recognition_predictor
    return recognition_predictor(arch='crnn_vgg16_bn', pretrained=True)

def load_trocr(models_dir):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    local_dir = str(models_dir / "trocr_local")
    cache_dir = str(models_dir / "trocr")
    # 優先使用已存完整本地模型（無警告），否則回退至 HF cache
    if (models_dir / "trocr_local" / "config.json").exists():
        processor = TrOCRProcessor.from_pretrained(local_dir, local_files_only=True, use_fast=False)
        model     = VisionEncoderDecoderModel.from_pretrained(local_dir, local_files_only=True)
    else:
        try:
            processor = TrOCRProcessor.from_pretrained(TROCR_MODEL, cache_dir=cache_dir, local_files_only=True, use_fast=False)
            model     = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL, cache_dir=cache_dir, local_files_only=True)
        except Exception:
            processor = TrOCRProcessor.from_pretrained(TROCR_MODEL, cache_dir=cache_dir, use_fast=False)
            model     = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL, cache_dir=cache_dir)
    model.eval()
    return processor, model

def load_surya():
    from surya.recognition import RecognitionPredictor, FoundationPredictor
    return RecognitionPredictor(foundation_predictor=FoundationPredictor())


# ── 推論（僅辨識，不含載入）─────────────────────────────────────────────

def run_easyocr(processed, reader):
    rects, texts = [], []
    for (bbox, text, _prob) in (reader.readtext(processed) or []):
        pts = np.array(bbox, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        rects.append((x, y, w, h))
        texts.append(text)
    pairs = sorted(zip(rects, texts), key=lambda p: (p[0][1], p[0][0]))
    return merge_same_row_rects([p[0] for p in pairs], [p[1] for p in pairs])

def run_easyocr_crops(crops, reader):
    texts = [""] * len(crops)
    for i, crop in enumerate(crops):
        if crop.size == 0:
            continue
        results = reader.readtext(crop) or []
        if results:
            results.sort(key=lambda r: r[0][0][0])
            texts[i] = " ".join(r[1] for r in results)
    return texts

def run_doctr(crops, predictor):
    texts, rgb_crops, valid_idx = [""] * len(crops), [], []
    for i, crop in enumerate(crops):
        if crop.size == 0:
            continue
        rgb_crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        valid_idx.append(i)
    if rgb_crops:
        results = predictor(rgb_crops)
        for out_i, orig_i in enumerate(valid_idx):
            texts[orig_i] = results[out_i][0] if results[out_i] else ""
    return texts

def run_surya(crops, rec_predictor):
    texts = [""] * len(crops)
    pil_crops, valid_idx = [], []
    for i, crop in enumerate(crops):
        if crop.size == 0:
            continue
        pil_crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        valid_idx.append(i)
    if pil_crops:
        bboxes  = [[[0, 0, img.width, img.height]] for img in pil_crops]
        results = rec_predictor(pil_crops, [["en"]] * len(pil_crops), bboxes=bboxes)
        for out_i, orig_i in enumerate(valid_idx):
            raw = " ".join(tl.text for tl in results[out_i].text_lines if tl.text)
            texts[orig_i] = raw.translate(_DIGIT_FIXES)
    return texts

def run_trocr(crops, trocr_processor, trocr_model):
    texts = [""] * len(crops)
    for i, crop in enumerate(crops):
        if crop.size == 0:
            continue
        pil_img      = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        pixel_values = trocr_processor(images=pil_img, return_tensors="pt").pixel_values
        with torch.no_grad():
            generated_ids = trocr_model.generate(pixel_values, max_new_tokens=30)
        texts[i] = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return texts

# ── 主流程 ─────────────────────────────────────────────────────────────────

def _block_crops(processed_bgr, rects):
    """回傳各偵測塊（含邊距）的裁切影像清單，順序與 rects 對應。"""
    ih, iw = processed_bgr.shape[:2]
    crops = []
    for x, y, bw, bh in rects:
        x1, x2 = max(0, x - BLOCK_BORDER), min(iw, x + bw + BLOCK_BORDER)
        y1, y2 = max(0, y - BLOCK_BORDER), min(ih, y + bh + BLOCK_BORDER)
        crops.append(processed_bgr[y1:y2, x1:x2])
    return crops


def _vstack_crops(crops):
    """將多張裁切塊縱向拼接為單張影像（寬度對齊至最大值）。"""
    if not crops:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    max_w = max(c.shape[1] for c in crops)
    padded = []
    for c in crops:
        pad = max_w - c.shape[1]
        padded.append(np.pad(c, ((0, 0), (0, pad), (0, 0))) if c.ndim == 3
                      else np.pad(c, ((0, 0), (0, pad))))
    return np.vstack(padded)


def main():
    argv = [a for a in sys.argv[1:] if a != '--debug']
    camera_index = int(argv[0]) if argv else None

    _TEST_DIR.mkdir(exist_ok=True)

    # ── 0. 模型預載（並行）──────────────────────────────────────────────
    print("模型載入中...", flush=True)
    t_wall_start = time.time()

    def _timed(fn, *args):
        t = time.time(); r = fn(*args); return r, time.time() - t

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_easy  = pool.submit(_timed, load_easyocr, _MODELS_DIR)
        fut_doctr = pool.submit(_timed, load_doctr,   _MODELS_DIR)
        fut_trocr = pool.submit(_timed, load_trocr,   _MODELS_DIR)
        fut_surya = pool.submit(_timed, load_surya)
        reader,                  t_load_easy  = fut_easy.result()
        predictor,               t_load_doctr = fut_doctr.result()
        (trocr_proc, trocr_model), t_load_trocr = fut_trocr.result()
        surya_predictor,         t_load_surya = fut_surya.result()

    t_wall_load = time.time() - t_wall_start
    print(f"  EasyOCR  載入完成  ({t_load_easy:.2f}s)", flush=True)
    print(f"  DocTR    載入完成  ({t_load_doctr:.2f}s)", flush=True)
    print(f"  TrOCR    載入完成  ({t_load_trocr:.2f}s)", flush=True)
    print(f"  Surya    載入完成  ({t_load_surya:.2f}s)", flush=True)
    print(f"  ── 並行總耗時: {t_wall_load:.2f}s\n", flush=True)

    # ── 1. 擷取畫面 ──────────────────────────────────────────────────────
    print("擷取畫面中...", flush=True)
    frame = capture_frame(camera_index)
    if frame is None:
        print("[Error] 無法開啟攝影機，請確認攝影機連接或指定正確的 camera_index。", flush=True)
        sys.exit(1)

    # ── 2. 瓶子 / 方向偵測 ───────────────────────────────────────────────
    rx, ry, rw, rh = RED_ROI
    red_region = frame[ry:ry+rh, rx:rx+rw]
    red_gray   = cv2.cvtColor(red_region, cv2.COLOR_BGR2GRAY)
    red_ratio  = float(np.sum(red_gray < CHECK_RED_THRESH) / red_gray.size)

    bx, by, bw, bh = BLUE_ROI
    blue_region = frame[by:by+bh, bx:bx+bw]
    blue_gray   = cv2.cvtColor(blue_region, cv2.COLOR_BGR2GRAY)
    blue_ratio  = float(np.sum(blue_gray < CHECK_BLUE_THRESH) / blue_gray.size)

    print(f"[偵測結果]")
    print(f"  紅框暗色比例: {red_ratio:.3f}  (門檻 {CHECK_RED_RATIO}) → {'有瓶子' if red_ratio < CHECK_RED_RATIO else '無瓶子'}")
    print(f"  藍框暗色比例: {blue_ratio:.3f}  (門檻 {CHECK_BLUE_RATIO}) → {'方向正確' if blue_ratio >= CHECK_BLUE_RATIO else '瓶口朝下（裝反）'}")

    # ── 3. OCR 前處理 ─────────────────────────────────────────────────────
    cropped = crop_by_roi(frame, *ROI)

    # ── 4. EasyOCR 偵測框 ────────────────────────────────────────────────
    print("\n[EasyOCR] 偵測文字框...", flush=True)
    t0 = time.time()
    rects, _ = run_easyocr(cropped, reader)
    print(f"  偵測耗時: {time.time() - t0:.2f}s  偵測到 {len(rects)} 行", flush=True)

    if not rects:
        print("\n[Warning] EasyOCR 未偵測到任何文字框，跳過後續辨識。", flush=True)
        sys.exit(0)

    # 裁切塊 → 灰階 → CLAHE → BGR
    crops = [
        cv2.cvtColor(_CLAHE.apply(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)
        for c in _block_crops(cropped, rects)
    ]
    cv2.imwrite(str(_TEST_DIR / "easyOCR.jpg"), _vstack_crops(crops))
    print(f"  已儲存: easyOCR.jpg", flush=True)

    # ── 5. EasyOCR / DocTR / TrOCR / Surya 並行辨識 ────────────────────
    print("\n[EasyOCR] 辨識...", flush=True)
    print("[DocTR] 辨識...", flush=True)
    print("[TrOCR] 辨識...", flush=True)
    print("[Surya] 辨識...", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        def _easy():
            t = time.time()
            result = run_easyocr_crops(crops, reader)
            return result, time.time() - t

        def _doctr():
            t = time.time()
            result = run_doctr(crops, predictor)
            return result, time.time() - t

        def _trocr():
            t = time.time()
            result = run_trocr(crops, trocr_proc, trocr_model)
            return result, time.time() - t

        def _surya():
            t = time.time()
            result = run_surya(crops, surya_predictor)
            return result, time.time() - t

        fut_e  = pool.submit(_easy)
        fut_d  = pool.submit(_doctr)
        fut_tr = pool.submit(_trocr)
        fut_su = pool.submit(_surya)
        easy_texts,  t_easy  = fut_e.result()
        doctr_texts, t_doctr = fut_d.result()
        trocr_texts, t_trocr = fut_tr.result()
        surya_texts, t_surya = fut_su.result()

    print(f"  (DocTR / TrOCR / Surya 使用相同裁切塊，已於 easyOCR.jpg 儲存)", flush=True)

    print(f"  DocTR 耗時: {t_doctr:.2f}s  結果: {doctr_texts}", flush=True)
    print(f"  TrOCR 耗時: {t_trocr:.2f}s  結果: {trocr_texts}", flush=True)
    print(f"  Surya 耗時: {t_surya:.2f}s  結果: {surya_texts}", flush=True)

    # ── 6. 投票（EasyOCR / DocTR / TrOCR）+ Surya 單獨領域規則 ─────────
    voted_contents, norm_per_row, surya_norms = [], [], []
    for i, (raw_e, raw_d, raw_tr, raw_su) in enumerate(zip(easy_texts, doctr_texts, trocr_texts, surya_texts)):
        fmt     = ROW_FORMATS[i] if i < len(ROW_FORMATS) else 'alphanumeric'
        norm_e  = normalize_content(raw_e,  fmt)
        norm_d  = normalize_content(raw_d,  fmt)
        norm_tr = normalize_content(raw_tr, fmt)
        norm_su = normalize_content(raw_su, fmt)
        voted   = vote_chars([norm_e, norm_d, norm_tr])   # Surya 不參與投票
        voted_contents.append(voted)
        norm_per_row.append((norm_e, norm_d, norm_tr))
        surya_norms.append(norm_su)

    voted_contents  = apply_domain_rules(voted_contents, norm_per_row)
    surya_contents  = apply_domain_rules(list(surya_norms), [(x,) for x in surya_norms])
    labels          = [f"{ROW_LABELS[i]}:{cnt}" for i, cnt in enumerate(voted_contents[:len(ROW_LABELS)])]
    surya_labels    = [f"{ROW_LABELS[i]}:{cnt}" for i, cnt in enumerate(surya_contents[:len(ROW_LABELS)])]
    valid           = _validate_final_results(labels)
    print(f"[DEBUG] 載入時間（並行壁時 {t_wall_load:.2f}s）— EasyOCR: {t_load_easy:.2f}s  DocTR: {t_load_doctr:.2f}s  TrOCR: {t_load_trocr:.2f}s  Surya: {t_load_surya:.2f}s", flush=True)
    print(f"[DEBUG] DocTR 辨識時間: {t_doctr:.2f}s", flush=True)
    print(f"[DEBUG] TrOCR 辨識時間: {t_trocr:.2f}s", flush=True)
    print(f"[DEBUG] Surya 辨識時間: {t_surya:.2f}s", flush=True)
    print(f"[DEBUG] EasyOCR 辨識時間: {t_easy:.2f}s", flush=True)
    print("===========", flush=True)

    # ── 7. 結果輸出 ───────────────────────────────────────────────────────
    print("\n[各引擎原始輸出]", flush=True)
    header = f"{'行':>4}  {'EasyOCR':>16}  {'DocTR':>16}  {'TrOCR':>16}  {'Surya':>16}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for i, (e, d, tr, su) in enumerate(zip(easy_texts, doctr_texts, trocr_texts, surya_texts)):
        label = ROW_LABELS[i] if i < len(ROW_LABELS) else str(i)
        print(f"{label:>4}  {e:>16}  {d:>16}  {tr:>16}  {su:>16}", flush=True)

    print("\n[最終結果]", flush=True)
    print(f"  {'EasyOCR/DocTR/TrOCR 投票':<28}  {'Surya 單獨'}", flush=True)
    print(f"  {'-'*26:<28}  {'-'*14}", flush=True)
    for v, s in zip(labels, surya_labels):
        print(f"  {v:<28}  {s}", flush=True)
    print(f"\n驗證（投票結果）: {'通過 ✓' if valid else '不通過 ✗'}", flush=True)
    print(f"\n影像已儲存至: {_TEST_DIR}", flush=True)


if __name__ == "__main__":
    main()
