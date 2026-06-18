@echo off
if "%1"=="_run_" goto :run
cmd /k "%~f0" _run_
exit /b 0

:run
setlocal EnableDelayedExpansion

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "VENV_DIR=%PROJECT_DIR%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "MODELS_DIR=%PROJECT_DIR%\models"
set "_DID_INSTALL=0"

echo ================================================
echo   OCR Install Script
echo ================================================
echo.

:: --- [1/3] Create virtual environment ---
if exist "%VENV_PY%" (
    echo [1/3] Virtual environment already exists, skipping.
) else (
    set "_DID_INSTALL=1"
    echo [1/3] Creating virtual environment...

    :: Detect Python 3.12 �X try multiple locations
    set "PYTHON_EXE="

    :: 1) Python Launcher (py.exe)
    py -3.12 --version >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%i in ('py -3.12 -c "import sys; print(sys.executable)"') do set "PYTHON_EXE=%%i"
    )

    :: 2) Default user-install path
    if not defined PYTHON_EXE (
        if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
            set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        )
    )

    :: 3) System-wide default path
    if not defined PYTHON_EXE (
        if exist "C:\Python312\python.exe" (
            set "PYTHON_EXE=C:\Python312\python.exe"
        )
    )

    :: 4) python on PATH �X verify it is 3.12
    if not defined PYTHON_EXE (
        python -c "import sys; exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
        if not errorlevel 1 (
            for /f "delims=" %%i in ('python -c "import sys; print(sys.executable)"') do set "PYTHON_EXE=%%i"
        )
    )

    if not defined PYTHON_EXE (
        set "_DID_INSTALL=1"
        echo [2/3] Python 3.12 not found. Downloading installer...
        del "%PROJECT_DIR%\python-3.12-installer.exe" >nul 2>&1
        curl -L --progress-bar -o "%PROJECT_DIR%\python-3.12-installer.exe" "https://www.python.org/ftp/python/3.12.6/python-3.12.6-amd64.exe"
        if errorlevel 1 (
            echo [ERROR] Failed to download Python 3.12.
            echo         Please check your internet connection and manually install from
            echo         https://www.python.org/downloads/
            goto :end_pause
        )
        echo       Installing Python 3.12 - please wait...
        "%PROJECT_DIR%\python-3.12-installer.exe" /quiet InstallAllUsers=1 PrependPath=1
        set "PYTHON_INSTALL_EXIT=!errorlevel!"
        del "%PROJECT_DIR%\python-3.12-installer.exe" >nul 2>&1
        if "!PYTHON_INSTALL_EXIT!"=="0" (
            echo       Python 3.12 installed successfully.
            timeout /t 2 >nul
            for /f "delims=" %%i in ('python -c "import sys; print(sys.executable)"') do set "PYTHON_EXE=%%i"
        ) else (
            echo [ERROR] Python 3.12 installation failed. Exit code: !PYTHON_INSTALL_EXIT!
            echo         Please manually install from https://www.python.org/downloads/
            goto :end_pause
        )
    )

    "!PYTHON_EXE!" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        goto :end_pause
    )
    echo       Done.
)
echo.

:: --- [2/3] Install Visual C++ Redistributable ---
echo [2/3] Checking Visual C++ Redistributable...
reg query "HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" >nul 2>&1
if not errorlevel 1 (
    echo       Already installed, skipping.
) else (
    set "_DID_INSTALL=1"
    echo       Not found. Downloading ^(~25 MB^)...
    del "%PROJECT_DIR%\vc_redist.x64.exe" >nul 2>&1
    curl -L --progress-bar -o "%PROJECT_DIR%\vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
    if errorlevel 1 (
        echo [ERROR] Download failed. Please check your internet connection.
        goto :end_pause
    )
    echo       Installing...
    "%PROJECT_DIR%\vc_redist.x64.exe" /install /quiet /norestart
    set "VC_EXIT=!errorlevel!"
    del "%PROJECT_DIR%\vc_redist.x64.exe" >nul 2>&1
    if "!VC_EXIT!"=="3010" (
        echo       Installed. Restart required before it takes effect.
    ) else if "!VC_EXIT!"=="0" (
        echo       Installed successfully.
    ) else (
        echo [ERROR] Installation failed. Exit code: !VC_EXIT!
        goto :end_pause
    )
)
echo.

:: --- [3/3] Install packages + Download OCR model weights ---
echo [3/3] Installing packages and downloading OCR model weights...
echo ------------------------------------------------

"%VENV_PY%" -m ensurepip --upgrade
"%VENV_PY%" -m pip install --no-cache-dir --index-url https://pypi.org/simple easyocr python-doctr[torch] "transformers>=4.51.2,<4.54.0" "surya-ocr==0.15.0" torch torchvision fastapi uvicorn opencv-python Pillow numpy wmi sentencepiece requests
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Please check your internet connection.
    goto :end_pause
)
"%VENV_PY%" -m pip uninstall ujson opencv-python-headless -y >nul 2>&1
"%VENV_PY%" -m pip install --no-cache-dir --force-reinstall --no-deps opencv-python >nul 2>&1

mkdir "%MODELS_DIR%\easyocr"   2>nul
mkdir "%MODELS_DIR%\doctr"     2>nul
mkdir "%MODELS_DIR%\trocr"     2>nul
mkdir "%MODELS_DIR%\surya"     2>nul

set "EASYOCR_STORAGE=%MODELS_DIR%\easyocr"
set "DOCTR_CACHE_DIR=%MODELS_DIR%\doctr"
set "TROCR_CACHE_DIR=%MODELS_DIR%\trocr"
set "MODEL_CACHE_DIR=%MODELS_DIR%\surya"

if exist "%MODELS_DIR%\easyocr\craft_mlt_25k.pth" (
    echo   [Model 1/4] EasyOCR already exists, skipping.
) else (
    set "_DID_INSTALL=1"
    echo   [Model 1/4] Downloading EasyOCR...
    "%VENV_PY%" -c "import os,easyocr; easyocr.Reader(['en'],gpu=False,verbose=True,model_storage_directory=os.environ['EASYOCR_STORAGE'])"
    if errorlevel 1 goto :model_error
)

dir /b "%MODELS_DIR%\doctr\models\crnn_vgg16*" >nul 2>&1
if not errorlevel 1 (
    echo   [Model 2/4] DocTR already exists, skipping.
) else (
    set "_DID_INSTALL=1"
    echo   [Model 2/4] Downloading DocTR ^(~80 MB^)...
    "%VENV_PY%" -c "from doctr.models import recognition_predictor; recognition_predictor(arch='crnn_vgg16_bn', pretrained=True)"
    if errorlevel 1 goto :model_error
)

dir /s /b "%MODELS_DIR%\trocr\*.safetensors" >nul 2>&1
if not errorlevel 1 (
    echo   [Model 3/4] TrOCR already exists, skipping.
) else (
    set "_DID_INSTALL=1"
    echo   [Model 3/4] Downloading TrOCR ^(~350 MB^)...
    "%VENV_PY%" -c "import os; from transformers import TrOCRProcessor, VisionEncoderDecoderModel; d=os.environ['TROCR_CACHE_DIR']; TrOCRProcessor.from_pretrained('microsoft/trocr-small-printed', cache_dir=d); VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-small-printed', cache_dir=d)"
    if errorlevel 1 goto :model_error
)

if exist "%MODELS_DIR%\surya\text_recognition\2025_08_01\" (
    echo   [Model 4/4] Surya already exists, skipping.
) else (
    set "_DID_INSTALL=1"
    echo   [Model 4/4] Downloading Surya ^(~300 MB^)...
    "%VENV_PY%" -c "from surya.recognition import RecognitionPredictor, FoundationPredictor; RecognitionPredictor(foundation_predictor=FoundationPredictor())"
    if errorlevel 1 goto :model_error
)

echo ------------------------------------------------
echo.
echo ================================================
if "!_DID_INSTALL!"=="0" (
    echo   All packages are already installed.
) else (
    echo   Installation complete!
)
echo ================================================
echo.
goto :eof

:model_error
echo ------------------------------------------------
echo [ERROR] Model download failed. See details above.

:end_pause
echo.
echo All packages are complete. Press Enter to close this window.
pause > nul
