@echo off
echo ============================================
echo   OrchestratedAGI -- One-Click Installer
echo ============================================
echo.

REM Check Python
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found. Install Python 3.10+ from https://python.org
    pause
    exit /b 1
)
for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Detected Python %PYVER%

REM Create virtual environment
if not exist ".venv\" (
    echo Creating virtual environment...
    python -m venv .venv
    echo Virtual environment created at .venv\
) else (
    echo Virtual environment already exists at .venv\
)

REM Activate and install
echo Installing dependencies (this may take a few minutes on first run)...
call .venv\Scripts\activate.bat
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
pip install -e . --quiet
echo All dependencies installed.

REM Create directories
if not exist "workspace\" mkdir workspace
if not exist ".agi_memory\chroma\" mkdir .agi_memory\chroma
echo Created workspace\ and .agi_memory\ directories.

echo.
echo ============================================
echo   Installation Complete!
echo ============================================
echo.
echo Next steps:
echo.
echo   1. Activate the virtual environment:
echo      .venv\Scripts\activate.bat
echo.
echo   2. Set your API key:
echo      set ANTHROPIC_API_KEY=your-key-here
echo      set OPENAI_API_KEY=your-key-here
echo      set GROQ_API_KEY=your-key-here
echo.
echo   3. Run your first task:
echo      agi run "Search for the latest Python version"
echo.
echo   4. Or try the examples:
echo      python examples\research_task.py
echo.
pause
