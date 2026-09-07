@echo off
title NSE Quant Research Platform
echo ======================================================================
echo   NSE INDIA CASH MARKET - QUANTITATIVE RESEARCH PLATFORM
echo ======================================================================
echo.
echo Starting dashboard server on http://127.0.0.1:8000 ...
echo Opening your browser in 3 seconds...
echo.
start "" "http://127.0.0.1:8000"
python run_server.py
pause
