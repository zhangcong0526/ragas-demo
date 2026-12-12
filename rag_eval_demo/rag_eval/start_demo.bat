@echo off
title RAGAS Demo Server - http://127.0.0.1:7860
cd /d D:\AICode\ragas-demo\rag_eval_demo\rag_eval
echo ============================================
echo  RAGAS Demo Server
echo  URL    : shown below (usually http://127.0.0.1:7860)
echo  Stop   : close this window (Ctrl+C also works)
echo  Log    : logs\server_YYYYMMDD_HHMMSS.log (written by the app itself)
echo ============================================
echo.
echo Starting server (first launch loads models, ~20s)...
echo Browser will open automatically when ready.
echo.
uv run python -u app.py
echo.
echo Server exited. Check the logs folder for the full log file.
pause
