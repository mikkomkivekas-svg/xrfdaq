@echo off
cd /d "%~dp0"
python -m xrfdaq
if errorlevel 1 pause
