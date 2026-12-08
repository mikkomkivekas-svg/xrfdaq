@echo off
cd /d "%~dp0"
python -m dpp3inline
if errorlevel 1 pause
