@echo off
echo ===================================================
echo   Generating Full Dataset Evaluation Metrics
echo ===================================================
echo.
echo NOTE: This will run the AI model against the entire test dataset!
echo It may take several minutes to process all images.
echo.
echo Please wait...
python training/test_model.py
echo.
echo ===================================================
echo Evaluation Complete!
echo You can find the summary and images inside the 'result' folder.
echo ===================================================
pause
