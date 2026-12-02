@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
start "" http://127.0.0.1:8777
python -X utf8 -m sonapse_platonic.gui 8777
