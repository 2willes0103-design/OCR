"""
執行一次：將 TrOCR 模型存成完整本地檔（含 pooler 權重）。
之後 ocr_test.py 從 models/trocr_local/ 載入，不再出現警告。
"""
from pathlib import Path
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import warnings, logging

logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

HERE       = Path(__file__).parent
CACHE_DIR  = str(HERE / "models" / "trocr")
SAVE_DIR   = HERE / "models" / "trocr_local"
MODEL_NAME = "microsoft/trocr-small-printed"

print(f"載入模型（第一次會出現警告，屬正常）...")
try:
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True, use_fast=False)
    model     = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, local_files_only=True)
except Exception:
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, use_fast=False)
    model     = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)

print(f"儲存完整模型至 {SAVE_DIR} ...")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
processor.save_pretrained(str(SAVE_DIR))
model.save_pretrained(str(SAVE_DIR))

print("完成。之後載入請使用：")
print(f"  TrOCRProcessor.from_pretrained(r'{SAVE_DIR}', local_files_only=True, use_fast=False)")
print(f"  VisionEncoderDecoderModel.from_pretrained(r'{SAVE_DIR}', local_files_only=True)")
