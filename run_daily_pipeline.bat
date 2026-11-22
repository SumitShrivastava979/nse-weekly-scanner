@echo off
cd /d D:\Projects\nse_scanner
for /f "usebackq tokens=1,* delims==" %%a in (".env") do set "%%a=%%b"
D:\Projects\nse_scanner\.venv\Scripts\python.exe -m src.data.daily_updater >> D:\Projects\nse_scanner\reports\daily_run.log 2>&1
D:\Projects\nse_scanner\.venv\Scripts\python.exe -m src.notify.email_digest >> D:\Projects\nse_scanner\reports\daily_run.log 2>&1
