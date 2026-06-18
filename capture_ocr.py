"""OCR 影像擷取腳本"""

import sys, io, ctypes
ctypes.windll.kernel32.SetConsoleOutputCP(65001)
ctypes.windll.kernel32.SetConsoleCP(65001)
# reconfigure() modifies the existing stream in-place; safer than creating a new wrapper
# which can cause cross-thread write failures when both share the same buffer.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
elif hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import contextlib
import json
import os
import re
import threading
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message=".*pin_memory.*")


@contextlib.contextmanager
def _quiet_stderr():
    """暫時把 C 層 stderr fd 導向 NUL，壓制 DSHOW 的 WARN 訊息。"""
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)

_HERE       = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
_MODELS_DIR = _HERE / "models"

import cv2
import numpy as np
from PIL import Image

_DEFAULTS: dict = {"camera_index": None, "port": 8000, "debug": False}


def load_config() -> dict:
    p = _HERE / "config.json"
    if p.exists():
        try:
            return {**_DEFAULTS, **json.loads(p.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return dict(_DEFAULTS)


def save_config(cfg: dict) -> None:
    (_HERE / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")



_DEBUG = True


def set_debug(flag: bool) -> None:
    global _DEBUG
    _DEBUG = flag


# 攝影機解析度 645×560，所有框座標格式：x, y, w, h
ROI               = (97,  67, 424, 371)   # 綠框：OCR 辨識範圍，裁切後送入三引擎
BLUE_ROI          = (84,  13, 427,  50)   # 藍框：瓶口方向偵測，暗色占比高 → 方向正確
RED_ROI           = (526,  8,  99, 102)   # 紅框：有無瓶子偵測，暗色占比低 → 有瓶子
CHECK_BLUE_THRESH = 65                    # 藍框閾值
CHECK_BLUE_RATIO  = 0.50                  # 藍框比例門檻
BINARIZE_THRESH   = 120    # 灰階二值化閾值
CLOSE_KERNEL_SIZE = 3      # 形態學閉運算核大小（填補字元裂縫）
CLOSE_ITERATIONS  = 1      # 閉運算次數
BLOCK_BORDER      = 10     # 送入 Surya/Tesseract 前每個字塊的額外邊距（px）
ROW_FORMATS       = ['digits_only', 'alphanumeric']  # 各行格式：第0行純數字，第1行英數
ROW_LABELS        = ['MFD', 'LOT']                    # 各行對應標籤

_CLAHE_GRAY = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

_DIGIT_FIXES  = str.maketrans('OISBZ', '01582')
MONTH_LETTERS = tuple('123456789ABC')  # 1-9月→'1'-'9'，10月→'A'，11月→'B'，12月→'C'


class OCREngineError(Exception):
    pass


# ── 影像前處理 ─────────────────────────────────────────────────────────

def crop_by_roi(image: np.ndarray, rx: int, ry: int, rw: int, rh: int) -> np.ndarray:
    # 依 ROI 座標安全裁切，超出邊界自動截斷
    ih, iw = image.shape[:2]
    x1, y1 = min(rx, iw), min(ry, ih)
    return image[y1:min(ry+rh, ih), x1:min(rx+rw, iw)]


def to_gray(image: np.ndarray) -> np.ndarray:
    # 灰階化 → CLAHE 對比增強 → 固定閾值二值化（供 EasyOCR / Surya / Tesseract）
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = _CLAHE_GRAY.apply(gray)
    _, binary = cv2.threshold(enhanced, BINARIZE_THRESH, 255, cv2.THRESH_BINARY)
    return binary


def close_gaps(binary: np.ndarray) -> np.ndarray:
    # 形態學閉運算：填補字元筆劃裂縫，改善辨識率
    inv    = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE))
    return cv2.bitwise_not(cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=CLOSE_ITERATIONS))



# ── 偵測框工具 ─────────────────────────────────────────────────────────

def merge_same_row_rects(  # 將同一行的偵測框合併為單一行框
    rects: list[tuple[int,int,int,int]],
    texts: list[str],
    cy_ratio: float = 0.6,
) -> tuple[list, list]:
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
        xs  = [r[0]       for r, _ in group]
        ys  = [r[1]       for r, _ in group]
        x2s = [r[0]+r[2]  for r, _ in group]
        y2s = [r[1]+r[3]  for r, _ in group]
        result_rects.append((min(xs), min(ys), max(x2s)-min(xs), max(y2s)-min(ys)))
        result_texts.append(" ".join(t for _, t in group))
    pairs = sorted(zip(result_rects, result_texts), key=lambda p: (p[0][1], p[0][0]))
    return [p[0] for p in pairs], [p[1] for p in pairs]



# ── 投票與格式驗證 ─────────────────────────────────────────────────────

def normalize_content(text: str, fmt: str) -> str:  # 跳過前綴3碼+分隔符，依 fmt 過濾內容字元
    t = re.sub(r'\s', '', text).upper()
    rest = t[3:] if len(t) > 3 else ''
    content = rest[1:] if rest and rest[0] in '.:;,' else rest
    if fmt == 'digits_only':
        content = re.sub(r'[^0-9]', '', content.translate(_DIGIT_FIXES))
        return content[-8:] if len(content) > 8 else content
    return re.sub(r'[^A-Z0-9]', '', content)


def vote_chars(strings: list[str]) -> str:  # 三引擎內容逐字元多數決投票
    if not strings:
        return ''
    result = []
    for i in range(max(len(s) for s in strings)):
        pool = [s[i] for s in strings if i < len(s)]
        result.append(Counter(pool).most_common(1)[0][0])
    return ''.join(result)


def vote_four_chars(candidates: list[str], surya: str) -> str:
    # candidates = [norm_e, norm_d, norm_t]；平局時優先採用 surya 字元
    all_strs = candidates + [surya]
    max_len = max((len(s) for s in all_strs), default=0)
    result = []
    for i in range(max_len):
        pool = [s[i] for s in all_strs if i < len(s)]
        counts = Counter(pool)
        top = counts.most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            result.append(top[0][0])
        else:
            result.append(surya[i] if i < len(surya) else top[0][0])
    return ''.join(result)


def _row_disagreements(a: str, b: str, c: str) -> int:
    """計算三個字串逐字元有幾個位置不完全相同。"""
    max_len = max(len(a), len(b), len(c), 0)
    return sum(
        len({s[i] for s in (a, b, c) if i < len(s)}) > 1
        for i in range(max_len)
    )


def _fix_mfd_content(content: str) -> str:
    d = re.sub(r'[^0-9]', '', content)[:8].ljust(8, '0')
    return d


def _mfd_to_lot_year(mfd_digits: str) -> str | None:
    """從 MFD 的 8 位數字取後兩位年份（YYYY → YY），失敗回傳 None"""
    try:
        return mfd_digits[2:4]
    except IndexError:
        return None


def _mfd_to_lot_month(mfd_digits: str) -> str | None:
    """從 MFD 的 8 位數字推算對應的 LOT 月份字元，失敗回傳 None"""
    try:
        m = int(mfd_digits[4:6])
        if 1 <= m <= 9:
            return str(m)
        if m == 10: return 'A'
        if m == 11: return 'B'
        if m == 12: return 'C'
    except (ValueError, IndexError):
        pass
    return None


def _fix_lot_content(
    content: str,
    fallback_contents: list[str],
    mfd_year: str | None = None,
    mfd_month_char: str | None = None,
) -> str:
    c           = re.sub(r'[^A-Z0-9]', '', content).ljust(6, '0')[:6]
    yy, x, nnn = c[0:2], c[2], c[3:6]
    if mfd_year is not None:
        yy = mfd_year               # MFD 年份直接覆蓋
    if mfd_month_char is not None:
        x = mfd_month_char          # MFD 月份直接覆蓋，不依賴 OCR 投票
    elif x not in MONTH_LETTERS:
        for fb in fallback_contents:
            fb_c = re.sub(r'[^A-Z0-9]', '', fb)
            if len(fb_c) > 2 and fb_c[2] in MONTH_LETTERS:
                x = fb_c[2]
                break
    return yy + x + nnn


def apply_domain_rules(
    voted_contents: list[str],
    norm_per_row: list[tuple[str,str,str]],
) -> list[str]:
    result = list(voted_contents)
    if result:
        result[0] = _fix_mfd_content(result[0])
    if len(result) > 1 and len(norm_per_row) > 1:
        fallbacks      = list(norm_per_row[1])
        mfd_year       = _mfd_to_lot_year(result[0])
        mfd_month_char = _mfd_to_lot_month(result[0])
        result[1] = _fix_lot_content(result[1], fallbacks, mfd_year, mfd_month_char)
    return result


def _validate_final_results(labels: list[str]) -> bool:
    if len(labels) < len(ROW_LABELS):
        return False
    # Row 0: MFD — 8 digits, month 01-12, day 01-31
    mfd = labels[0].split(':', 1)[1] if ':' in labels[0] else ''
    if not re.fullmatch(r'\d{8}', mfd):
        return False
    if not (1 <= int(mfd[4:6]) <= 12 and 1 <= int(mfd[6:8]) <= 31):
        return False
    # Row 1: LOT — YYxNNN, x = A-L
    lot = labels[1].split(':', 1)[1] if ':' in labels[1] else ''
    if not re.fullmatch(r'[0-9]{2}[1-9ABC][0-9]{3}', lot):
        return False
    return True


# ── OCR 引擎 ──────────────────────────────────────────────────────────

class EasyOCREngine:  # 通用文字偵測引擎，負責找出文字位置（rects）與初步辨識
    def __init__(self):
        self._model = None  # easyocr.Reader | None

    def load(self):
        if self._model is None:
            import logging, easyocr
            logging.getLogger('easyocr').setLevel(logging.ERROR)
            _t0 = time.time()
            self._model = easyocr.Reader(
                ["en"], gpu=False, verbose=False,
                model_storage_directory=str(_MODELS_DIR / "easyocr"),
            )
            if _DEBUG:
                print(f"[DEBUG] [載入] EasyOCR 完成: {time.time()-_t0:.2f}s", flush=True)

    def __call__(self, processed: np.ndarray) -> tuple[list, list]:
        self.load()
        inp = processed
        rects, texts = [], []
        for (bbox, text, _prob) in (self._model.readtext(inp) or []):
            pts = np.array(bbox, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            rects.append((x, y, w, h))
            texts.append(text)
        pairs = sorted(zip(rects, texts), key=lambda p: (p[0][1], p[0][0]))
        return merge_same_row_rects([p[0] for p in pairs], [p[1] for p in pairs])


class DocTROCREngine:  # DocTR OCR，依 EasyOCR 框位逐塊精細辨識印刷體
    def __init__(self):
        self._predictor = None

    def load(self):
        if self._predictor is None:
            import os
            os.environ.setdefault("DOCTR_CACHE_DIR", str(_MODELS_DIR / "doctr"))
            _t0 = time.time()
            from doctr.models import recognition_predictor
            self._predictor = recognition_predictor(arch='crnn_vgg16_bn', pretrained=True)
            if _DEBUG:
                print(f"[DEBUG] [載入] DocTR 完成: {time.time()-_t0:.2f}s", flush=True)

    def __call__(self, cropped: np.ndarray, rects: list[tuple[int,int,int,int]]) -> list[str]:
        self.load()
        if not rects:
            return []
        ih, iw = cropped.shape[:2]
        texts, crops, valid_idx = [""] * len(rects), [], []
        for i, (x, y, bw, bh) in enumerate(rects):
            x1, x2 = max(0, x - BLOCK_BORDER), min(iw, x + bw + BLOCK_BORDER)
            y1, y2 = max(0, y - BLOCK_BORDER), min(ih, y + bh + BLOCK_BORDER)
            region = cropped[y1:y2, x1:x2]
            if region.size == 0:
                continue
            crops.append(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
            valid_idx.append(i)
        if crops:
            results = self._predictor(crops)
            for out_i, orig_i in enumerate(valid_idx):
                texts[orig_i] = results[out_i][0] if results[out_i] else ""
        return texts


class TrOCREngine:  # TrOCR（microsoft/trocr-small-printed），依 EasyOCR 框位逐塊辨識
    _CACHE_DIR = str(_MODELS_DIR / "trocr")

    def __init__(self):
        self._processor = None
        self._model = None

    def load(self):
        if self._processor is None:
            from transformers import logging as _hf_log
            _hf_log.set_verbosity_error()
            _t0 = time.time()
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self._processor = TrOCRProcessor.from_pretrained(
                "microsoft/trocr-small-printed",
                cache_dir=self._CACHE_DIR,
                local_files_only=True,
                use_fast=False,
            )
            self._model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-small-printed",
                cache_dir=self._CACHE_DIR,
                local_files_only=True,
            )
            self._model.eval()
            if _DEBUG:
                print(f"[DEBUG] [載入] TrOCR 完成: {time.time()-_t0:.2f}s", flush=True)

    def __call__(self, cropped: np.ndarray, rects: list[tuple[int,int,int,int]]) -> list[str]:
        self.load()
        if not rects:
            return []
        import torch
        ih, iw = cropped.shape[:2]
        pil_crops, valid_idx = [], []
        texts = [""] * len(rects)
        for i, (x, y, bw, bh) in enumerate(rects):
            x1, x2 = max(0, x - BLOCK_BORDER), min(iw, x + bw + BLOCK_BORDER)
            y1, y2 = max(0, y - BLOCK_BORDER), min(ih, y + bh + BLOCK_BORDER)
            region = cropped[y1:y2, x1:x2]
            if region.size == 0:
                continue
            pil_crops.append(Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB)))
            valid_idx.append(i)
        if pil_crops:
            pixel_values = self._processor(images=pil_crops, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated_ids = self._model.generate(pixel_values, max_new_tokens=20)
            generated_texts = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
            for out_i, orig_i in enumerate(valid_idx):
                texts[orig_i] = generated_texts[out_i].strip()
        return texts


def _patch_surya_rope() -> None:
    """surya 0.14+ 移除了 'default' rope type，補回以相容舊模型（2025_09_23）。"""
    try:
        import torch
        from surya.common.surya.decoder import ROPE_INIT_FUNCTIONS
        if 'default' in ROPE_INIT_FUNCTIONS:
            return
        def _default_rope(config=None, device=None, seq_len=None, layer_type=None):
            base = float(getattr(config, 'rope_theta', 10000.0))
            head_dim = getattr(config, 'head_dim', None) or (
                config.hidden_size // config.num_attention_heads
            )
            inv_freq = 1.0 / (
                base ** (torch.arange(0, head_dim, 2, dtype=torch.int64)
                         .to(device=device, dtype=torch.float) / head_dim)
            )
            return inv_freq, 1.0
        ROPE_INIT_FUNCTIONS['default'] = _default_rope
    except Exception:
        pass


class SuryaEngine:  # 備援引擎（lazy load），驗證失敗時觸發，沿用 EasyOCR 框位逐塊辨識

    def __init__(self):
        self._predictor = None

    def load(self):
        if self._predictor is None:
            import os
            os.environ["MODEL_CACHE_DIR"] = str(_MODELS_DIR / "surya")
            _t0 = time.time()
            from surya.recognition import RecognitionPredictor, FoundationPredictor
            _patch_surya_rope()
            fp = FoundationPredictor()
            self._predictor = RecognitionPredictor(foundation_predictor=fp)
            if _DEBUG:
                print(f"[DEBUG] [載入] Surya 完成: {time.time()-_t0:.2f}s", flush=True)

    def __call__(self, cropped: np.ndarray, rects: list[tuple[int,int,int,int]]) -> list[str]:
        self.load()
        ih, iw = cropped.shape[:2]
        pil_image = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        if not rects:
            # EasyOCR 未偵測到文字框，讓 Surya 自動偵測整張圖
            results = self._predictor([pil_image])
            if results and results[0].text_lines:
                return [tl.text for tl in results[0].text_lines]
            return []
        bboxes = [
            [max(0, x - BLOCK_BORDER), max(0, y - BLOCK_BORDER),
             min(iw, x + bw + BLOCK_BORDER), min(ih, y + bh + BLOCK_BORDER)]
            for (x, y, bw, bh) in rects
        ]
        results = self._predictor([pil_image], bboxes=[bboxes])
        texts = [""] * len(rects)
        if results and results[0].text_lines:
            for i, tl in enumerate(results[0].text_lines):
                if i < len(texts):
                    texts[i] = tl.text
        return texts


# ── OCR 流程管理 ───────────────────────────────────────────────────────

class OCRPipeline:  # 統籌三引擎：EasyOCR 偵測框 → DocTR+TrOCR 並行辨識 → 投票+驗證輸出
    def __init__(self):
        self.easy    = EasyOCREngine()
        self.doctr   = DocTROCREngine()
        self.trocr   = TrOCREngine()
        self.surya   = SuryaEngine()          # 備援引擎，lazy load，驗證失敗才觸發
        self._pool       = ThreadPoolExecutor(max_workers=3)
        self._scan_lock  = threading.Lock()  # 串行化所有 scan 呼叫，避免並發衝突

    def preload(self):
        self.easy.load()
        self.doctr.load()
        self.trocr.load()
        self.surya.load()

    def scan(self, frame: np.ndarray, roi: tuple[int,int,int,int]) -> list[str]:
        with self._scan_lock:
            return self._scan_impl(frame, roi)

    def _scan_impl(self, frame: np.ndarray, roi: tuple[int,int,int,int]) -> list[str]:
        rx, ry, rw, rh = roi
        cropped = crop_by_roi(frame, rx, ry, rw, rh)
        binary = to_gray(cropped)
        processed = close_gaps(binary)
        processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

        # Step 1: EasyOCR 偵測框
        try:
            _t0 = time.time()
            rects, texts = self.easy(processed)
            t_easy = time.time() - _t0
            if _DEBUG:
                pass  # 個別引擎時間統一在下方彙整輸出
        except Exception as e:
            if _DEBUG:
                print(f"[DEBUG] EasyOCR 辨識失敗: {e}", flush=True)
            raise OCREngineError(f"EasyOCR: {e}") from e

        if not rects:
            return ["NO_BATCH"]

        # Step 2+3: DocTR + TrOCR 並行辨識（各自在執行緒內計時）
        def _run_doctr():
            _t = time.time()
            try:
                result = self.doctr(processed_bgr, rects)
                elapsed = time.time() - _t
                return result, elapsed
            except Exception as e:
                if _DEBUG:
                    print(f"[DEBUG] DocTR 辨識失敗: {e}", flush=True)
                raise

        def _run_trocr():
            _t = time.time()
            try:
                result = self.trocr(processed_bgr, rects)
                elapsed = time.time() - _t
                return result, elapsed
            except Exception as e:
                if _DEBUG:
                    print(f"[DEBUG] TrOCR 辨識失敗: {e}", flush=True)
                raise

        fut_d  = self._pool.submit(_run_doctr)
        fut_tr = self._pool.submit(_run_trocr)
        try:
            doctr_texts, t_doctr = fut_d.result()
        except Exception as e:
            if _DEBUG:
                print(f"[DEBUG] DocTR 執行緒例外: {e}", flush=True)
            raise OCREngineError(f"DocTR: {e}") from e
        try:
            trocr_texts, t_trocr = fut_tr.result()
        except Exception as e:
            if _DEBUG:
                print(f"[DEBUG] TrOCR 執行緒例外: {e}", flush=True)
            raise OCREngineError(f"TrOCR: {e}") from e

        all_norm_e, all_norm_d, all_norm_t = [], [], []
        voted_contents, norm_per_row = [], []
        for i, (raw_e, raw_d, raw_t) in enumerate(zip(texts, doctr_texts, trocr_texts)):
            fmt = ROW_FORMATS[i] if i < len(ROW_FORMATS) else 'alphanumeric'
            norm_e, norm_d, norm_t = [normalize_content(r, fmt) for r in (raw_e, raw_d, raw_t)]
            voted_contents.append(vote_chars([norm_e, norm_d, norm_t]))
            norm_per_row.append((norm_e, norm_d, norm_t))
            all_norm_e.append(norm_e)
            all_norm_d.append(norm_d)
            all_norm_t.append(norm_t)

        voted_contents = apply_domain_rules(voted_contents, norm_per_row)
        if _DEBUG:
            n = min(len(ROW_LABELS), len(all_norm_e))
            _SEP = "-" * 50
            _e_res = " / ".join(all_norm_e[i] for i in range(n))
            _d_res = " / ".join(all_norm_d[i] for i in range(n))
            _t_res = " / ".join(all_norm_t[i] for i in range(n))
            _t_e, _t_d, _t_t = f"{t_easy:.2f}s", f"{t_doctr:.2f}s", f"{t_trocr:.2f}s"
            print(_SEP, flush=True)
            print(f" {'引擎名稱':<6}  {'載入時間':<6}  {'辨識時間':<6}  辨識結果 (MFD / LOT)", flush=True)
            print(_SEP, flush=True)
            print(f" {'EasyOCR':<12}{_t_e:<12}{_t_e:<12}{_e_res}", flush=True)
            print(f" {'DocTR':<12}{_t_d:<12}{_t_d:<12}{_d_res}", flush=True)
            print(f" {'TrOCR':<12}{_t_t:<12}{_t_t:<12}{_t_res}", flush=True)
            print(_SEP, flush=True)

        labels = [f"{ROW_LABELS[i]}:{cnt}" for i, cnt in enumerate(voted_contents[:len(ROW_LABELS)])]

        # Surya fallback：驗證失敗 或 第一行三引擎差異超過 2 項
        _surya_reason = ''
        if not _validate_final_results(labels):
            _surya_reason = '三引擎驗證失敗'
        elif norm_per_row:
            e0, d0, t0 = norm_per_row[0]
            _diff = _row_disagreements(e0, d0, t0)
            if _diff > 2:
                _surya_reason = f'第一行三引擎差異 {_diff} 項'
        if _surya_reason:
            if _DEBUG:
                print(f"[DEBUG] {_surya_reason} → 啟動 Surya fallback", flush=True)
            try:
                _t_s = time.time()
                surya_texts = self.surya(processed_bgr, rects)
                t_surya = time.time() - _t_s
                if _DEBUG:
                    print(f"[DEBUG] Surya 辨識時間: {t_surya:.2f}s", flush=True)

                # EasyOCR 未找到框時，以 ROW_LABELS 數量為保底
                n_rows = len(norm_per_row) if norm_per_row else len(ROW_LABELS)
                surya_norms = [
                    normalize_content(
                        surya_texts[i] if i < len(surya_texts) else '',
                        ROW_FORMATS[i] if i < len(ROW_FORMATS) else 'alphanumeric',
                    )
                    for i in range(n_rows)
                ]
                # Surya 單獨先套用 domain rules
                surya_ruled = apply_domain_rules(list(surya_norms), [(n,) for n in surya_norms])

                # 四引擎逐字元投票（平局優先採信 surya_ruled）；無主引擎結果時直接採用 surya
                new_voted = [
                    vote_four_chars(list(norm_per_row[i]) if i < len(norm_per_row) else [],
                                    surya_ruled[i] if i < len(surya_ruled) else '')
                    for i in range(n_rows)
                ]
                # 再次 domain rules，確保 MFD→LOT 交叉修正仍有效
                extended_norm_per_row = [
                    (*(norm_per_row[i] if i < len(norm_per_row) else ('', '', '')),
                     surya_ruled[i] if i < len(surya_ruled) else '')
                    for i in range(n_rows)
                ]
                new_voted = apply_domain_rules(new_voted, extended_norm_per_row)

                if _DEBUG:
                    for i in range(min(len(ROW_LABELS), n_rows)):
                        raw_s = surya_texts[i] if i < len(surya_texts) else ''
                        sr    = surya_ruled[i] if i < len(surya_ruled) else ''
                        print(f"[DEBUG] Surya Row {i}: raw={raw_s!r} -> norm={surya_norms[i]!r} -> ruled={sr!r}", flush=True)
                    print(f"[DEBUG] 四引擎最終結果: {new_voted}", flush=True)

                labels = [f"{ROW_LABELS[i]}:{cnt}" for i, cnt in enumerate(new_voted[:len(ROW_LABELS)])]
            except Exception as e:
                import traceback
                print(f"[ERROR] Surya fallback 失敗: {e}", flush=True)
                if _DEBUG:
                    traceback.print_exc()

        return labels


# ── 瓶口方向檢查 ───────────────────────────────────────────────────────

def get_dark_ratio(frame: np.ndarray) -> float:
    bx, by, bw, bh = BLUE_ROI
    region = frame[by:by+bh, bx:bx+bw]
    if region.size == 0:
        return 0.0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return float(np.sum(gray < CHECK_BLUE_THRESH) / gray.size)


def check_bottle_orientation(frame: np.ndarray) -> bool:
    return get_dark_ratio(frame) >= CHECK_BLUE_RATIO


CHECK_RED_THRESH  = 25                        # 紅框閾值
CHECK_RED_RATIO   = 0.25                      # 紅框比例門檻


def get_red_dark_ratio(frame: np.ndarray) -> float:
    rx, ry, rw, rh = RED_ROI
    region = frame[ry:ry+rh, rx:rx+rw]
    if region.size == 0:
        return 1.0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    return float(np.sum(gray < CHECK_RED_THRESH) / gray.size)


# ── FastAPI 共用介面 ────────────────────────────────────────────────────

_pipeline_instance: "OCRPipeline | None" = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> "OCRPipeline":
    global _pipeline_instance
    if _pipeline_instance is None:
        with _pipeline_lock:                   # 避免多個請求同時建立兩份 pipeline
            if _pipeline_instance is None:
                _pipeline_instance = OCRPipeline()
                _pipeline_instance.preload()
    return _pipeline_instance


class _FrameGrabber:
    """背景執行緒持續讀幀，確保 scan 時取得的永遠是最新畫面"""

    def __init__(self):
        self._lock  = threading.Lock()
        self._frame: "np.ndarray | None" = None
        self._ok    = False
        self._cap: "cv2.VideoCapture | None" = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="frame-grabber")
        self._thread.start()

    def _open_cap(self) -> bool:
        cfg = load_config()
        cam_idx = cfg["camera_index"]
        indices = [] if cam_idx is None else [cam_idx]
        if 0 not in indices:
            indices.append(0)
        for idx in indices:
            with _quiet_stderr():
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  645)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 560)
                cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                self._cap = cap
                if idx != cam_idx:
                    print(f"[Camera] index {cam_idx} 無法開啟，改用 index {idx}", flush=True)
                return True
            cap.release()
        return False

    def _run(self):
        while True:
            try:
                if self._cap is None or not self._cap.isOpened():
                    if not self._open_cap():
                        time.sleep(1)
                        continue
                ret, frame = self._cap.read()
                if not ret:
                    self._cap.release()
                    self._cap = None
                with self._lock:
                    self._ok    = ret
                    self._frame = frame if ret else None
            except Exception:
                time.sleep(1)

    def get_latest(self) -> "tuple[bool, np.ndarray | None]":
        with self._lock:
            return self._ok, self._frame

    def reset_cap(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._ok = False
            self._frame = None



_grabber: "_FrameGrabber | None" = None


def _get_grabber() -> "_FrameGrabber":
    global _grabber
    if _grabber is None:
        _grabber = _FrameGrabber()
    return _grabber


def switch_camera(index: int) -> None:
    cfg = load_config()
    cfg["camera_index"] = index
    save_config(cfg)
    _get_grabber().reset_cap()



def scan_once_result() -> dict:
    ok, frame = _get_grabber().get_latest()
    if not ok or frame is None:
        return {"status": -2, "message": "Camara Error"} #找不到攝影機或無法讀取畫面

    red_ratio = get_red_dark_ratio(frame)
    if red_ratio >= CHECK_RED_RATIO:
        return {"status": -1, "message": "No Bottle"} #無瓶子

    if not check_bottle_orientation(frame):
        return {"status": 0, "message": "Flask Upside Down"} #培養瓶裝反了

    rx, ry, rw, rh = ROI
    try:
        labels = get_pipeline().scan(frame, (rx, ry, rw, rh))
    except Exception as e:
        if _DEBUG:
            import traceback
            print(f"[DEBUG] OCR 引擎例外: {e}", flush=True)
            traceback.print_exc()
        return {"status": -4, "message": "Unrecognizable"} #引擎執行期拋例外

    if labels == ["NO_BATCH"]:
        return {"status": -5, "message": "No Batch Number"} #此盒沒有批號

    results = {}
    for label in labels[:len(ROW_LABELS)]:
        if ":" in label:
            key, val = label.split(":", 1)
            results[key] = val
    if not _validate_final_results(labels):
        return {"status": -3, "message": "Recognition Error"} #四引擎投票後驗證仍失敗
    return {"status": 1, "results": results}


# ── 主程式（直接執行用）────────────────────────────────────────────────

def _draw_overlay(frame: np.ndarray, status: str, labels: list[str] | None = None,
                  blue_ratio: float | None = None, red_ratio: float | None = None) -> np.ndarray:
    disp = frame.copy()
    h = disp.shape[0]
    rx, ry, rw, rh = ROI
    bx, by, bw, bh = BLUE_ROI
    ex, ey, ew, eh = RED_ROI
    cv2.rectangle(disp, (rx, ry), (rx+rw, ry+rh), (0, 200,   0), 2)   # green: OCR ROI
    cv2.rectangle(disp, (bx, by), (bx+bw, by+bh), (255,   0,   0), 2)  # blue:  orientation
    cv2.rectangle(disp, (ex, ey), (ex+ew, ey+eh), (0,   0, 200), 2)   # red:   bottle detect
    line_h = 25
    if labels:
        y = h - line_h * (len(labels) + 1) - 5
        for lbl in labels:
            cv2.putText(disp, lbl, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            y += line_h
    cv2.putText(disp, status, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    if blue_ratio is not None:
        cv2.putText(disp, f"B:{blue_ratio:.2f}(>{CHECK_BLUE_RATIO})", (bx, by - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 80), 1, cv2.LINE_AA)
    if red_ratio is not None:
        cv2.putText(disp, f"R:{red_ratio:.2f}(>{CHECK_RED_RATIO})", (ex, ey - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1, cv2.LINE_AA)
    return disp


def main():
    if '--debug' in sys.argv:
        set_debug(True)
        print("[DEBUG] Debug mode 已啟用", flush=True)
    print("模型載入中，請稍候...", flush=True)
    _get_grabber()
    get_pipeline()
    print("載入完成，開始自動偵測（按 Ctrl+C 離開）", flush=True)

    DEBOUNCE = 2.0

    prev_has_bottle   = False
    bottle_trigger_at = 0.0

    try:
        while True:
            time.sleep(0.5)

            ok, frame = _get_grabber().get_latest()
            if not ok or frame is None:
                continue

            now = time.time()
            red_ratio  = get_red_dark_ratio(frame)
            blue_ratio = get_dark_ratio(frame)
            has_bottle = red_ratio < CHECK_RED_RATIO

            if _DEBUG:
                print(f"[DEBUG] red={red_ratio:.3f}(thr={CHECK_RED_RATIO})  blue={blue_ratio:.3f}(thr={CHECK_BLUE_RATIO})", flush=True)

            if has_bottle != prev_has_bottle:
                if has_bottle:
                    bottle_trigger_at = now
                else:
                    print("無瓶子", flush=True)
                prev_has_bottle = has_bottle

            if has_bottle and now - bottle_trigger_at >= DEBOUNCE:
                bottle_trigger_at = now + 9999
                if not check_bottle_orientation(frame):
                    print(f"培養瓶裝反了 (blue={blue_ratio:.3f})", flush=True)
                else:
                    print("辨識中...", flush=True)
                    try:
                        _t0 = time.time()
                        labels = get_pipeline().scan(frame, ROI)
                        _elapsed = time.time() - _t0
                        if labels == ["NO_BATCH"]:
                            print("此盒沒有批號", flush=True)
                        else:
                            _pairs = [lbl.split(":", 1) for lbl in labels if ":" in lbl]
                            _result_str = "  ".join(f"{k}: {v}" for k, v in _pairs)
                            print("[最終整合結果]", flush=True)
                            print(f"{_result_str} (總耗時: {_elapsed:.1f}s)", flush=True)
                    except Exception as e:
                        print(f"辨識錯誤: {e}", flush=True)
                    print("=" * 30, flush=True)

    except KeyboardInterrupt:
        print("程式結束")


if __name__ == "__main__":
    main()
