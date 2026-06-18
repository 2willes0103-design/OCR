# OCR 系統部署 SOP

## 前置條件

- 確認整包專案資料夾（`OCR_v2.2.1`）已複製到目標主機
- 確認主機可連線至網際網路（安裝階段需下載套件與模型）

---

## 步驟一：執行安裝程式

雙擊 `install.bat`

**說明：** 自動完成以下作業（已安裝者自動略過）：
- 建立 Python 3.12 虛擬環境（`.venv`）
- 安裝 Visual C++ Redistributable
- 安裝所有相依套件（EasyOCR、DocTR、TrOCR、Surya 等）
- 偵測四組 OCR 模型權重

**完成標誌：** 視窗最後顯示 `Installation complete!` 或 `All packages are already installed.`，按 Enter 關閉。

---

## 步驟二：建立 Service 服務

### 1. 確認專案路徑

執行前，先確認專案資料夾的實際位置（預設為 `C:\OCR_v2.0`）。
若放置於其他路徑（如 `D:\OCR_v2.2.1`），請將下方指令中 **所有** `C:\OCR_v2.0` 替換為實際路徑。

### 2. 以系統管理員身分執行 PowerShell

點擊 `Win`，搜尋 **Windows PowerShell**，點擊右鍵 → 選擇 **以系統管理員身分執行**

### 3. 執行 NSSM 安裝指令

將以下指令依序貼入 PowerShell 並按 Enter 執行：

```powershell

$dir = "C:\OCR_v2.0"
$nssm = "$dir\nssm.exe"
& $nssm install OCR_Server "$dir\.venv\Scripts\pythonw.exe"
& $nssm set OCR_Server AppParameters "-u `"$dir\fastapi_server.py`""
& $nssm set OCR_Server AppDirectory $dir
& $nssm set OCR_Server DisplayName "OCR API Server"
& $nssm set OCR_Server Start SERVICE_AUTO_START
```

### 4. 啟動服務

```powershell

& "C:\OCR_v2.0\nssm.exe" start OCR_Server
```

> 若路徑已更改，此行的 `C:\OCR_v2.0` 同樣需一併修改。

### 5. 確認服務已建立並啟動

按 `Win + R`，輸入 `services.msc`，按 Enter。

在服務清單中找到 **OCR API Server**，確認：
- **狀態**欄位顯示為**執行中 (Running)**
- **啟動類型**欄位顯示為**自動 (Automatic)**
**完成標誌：** 服務狀態顯示為**執行中 (Running)**。

### 6. 新增服務描述

如需新增服務描述，請以**系統管理員身份**的Powershell執行以下程式，並將 `在此段輸入描述`修改為所需描述內容。

```powershell

& "D:\OCR_v2.2.1\nssm.exe" set OCRService Description "在此段輸入描述"
```

---

## 步驟三：確認攝影機清單

雙擊 `攝影機選擇.bat`

**說明：** 掃描並列出電腦上所有可用的攝影機裝置名稱與編號，供後續在 API 切換時參考。

**完成標誌：** 視窗列出攝影機清單後按任意鍵關閉。

> 日後若需切換攝影機，開啟 `http://localhost:8000/docs`，於 `GET /preview` 的 `camera setting` 參數輸入攝影機名稱即可即時切換，無需重新執行此步驟。

---

## 步驟三：啟動／重新啟動 Windows 服務

**服務名稱：** `OCRService`（OCR API Server）

### 首次安裝服務

1. 在 `部署說明.md` 內找到 PowerShell 腳本，存成 `3_service_install.ps1`
2. 在該檔案上按右鍵 → **用 PowerShell 執行**（需管理員權限）
3. 確認最終狀態 `Status` 欄位顯示 **Running**，按 Enter 關閉

### 重新啟動服務

開啟「服務」管理員（任一方式）：

- 按 `Win + R`，輸入 `services.msc`，按 Enter
- 或在工作管理員 → 服務 → 找到 `OCRService`

找到 `OCRService`，右鍵選擇 **重新啟動**（或先「停止」再「啟動」）。

**完成標誌：** 服務狀態顯示為**執行中 (Running)**。

### 刪除此服務

欲刪除此服務，請以**系統管理員身份**的Powershell執行以下程式，並將 `OCR_Server` 此段改為刪除的服務。


```powershell

& "C:\OCR_v2.0\nssm.exe" remove OCR_Server confirm
```

---

## 驗證系統正常運作

| 驗證方式 | 說明 |
|---|---|
| 瀏覽器開啟 `http://localhost:8000/docs` | 顯示 FastAPI 文件頁面即代表 API 服務正常 |
