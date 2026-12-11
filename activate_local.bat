@echo off
REM PRISMA Local Activation Script
REM Sets up environment variables for local development

REM Set GSAS-II Path (Update this to match your installation)
set "GSAS2DIR=C:\path\to\GSAS-II"

REM Add to PYTHONPATH
set "PYTHONPATH=%GSAS2DIR%;%GSAS2DIR%\GSASII;%PYTHONPATH%"

echo ===================================================
echo  PRISMA Local Environment Activated
echo ===================================================
echo  GSAS-II Path: %GSAS2DIR%
echo.

REM Verify configuration
python scripts/verify_gsas.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [WARNING] GSAS-II verification failed.
    echo Please check the path in activate_local.bat
    pause
    exit /b 1
)

echo.
echo  Ready to run:
echo  - python run_prisma.py          (Main GUI)
echo  - python run_data_analyzer.py   (Data Analyzer GUI)
echo.

cmd /k
