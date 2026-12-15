@echo off
rem After editing the report or the slides: makes both PDFs and puts the new files into dist\ShapeVision_Submission(.zip).
rem Save and close them in Word and PowerPoint first. It never changes the Word or the PowerPoint file.
cd /d "%~dp0"
set PYTHONUTF8=1
echo Making the PDFs (Word and PowerPoint work in the background, about 20 s) ...
powershell -NoProfile -ExecutionPolicy Bypass -File tools\to_pdf.ps1
if errorlevel 1 goto failed
echo.
echo Updating the package ...
".venv\Scripts\python.exe" tools\build_packages.py --refresh
if errorlevel 1 goto failed
echo.
echo Done: dist\ShapeVision_Submission.zip
pause
exit /b 0
:failed
echo.
echo Stopped. Please read the message above.
pause
exit /b 1
