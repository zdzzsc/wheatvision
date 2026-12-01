@echo off
cd /d "%~dp0"
uv run wheat-counter
if errorlevel 1 pause
