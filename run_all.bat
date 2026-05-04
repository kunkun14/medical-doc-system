@echo off
setlocal

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境解释器: venv\Scripts\python.exe
    echo 请先创建并安装依赖后再运行本脚本。
    pause
    exit /b 1
)

set "PY=venv\Scripts\python.exe"

echo [1/2] 正在启动后端 API（uvicorn）...
start "MedicalDoc-API" cmd /k "cd /d ""%~dp0"" && ""%PY%"" -m uvicorn ui.api:app --reload --host 0.0.0.0 --port 8000"

timeout /t 2 >nul

echo [2/2] 正在启动前端页面（streamlit）...
start "MedicalDoc-UI" cmd /k "cd /d ""%~dp0"" && ""%PY%"" -m streamlit run ui/app.py"

echo.
echo 已启动前后端服务：
echo - API: http://127.0.0.1:8000
echo - UI : http://localhost:8501
echo.
echo 可直接关闭本窗口，服务会在新开的两个窗口中运行。
exit /b 0
