@echo off
:: ECG Lead Selection for Wearable MI Detection - full pipeline
:: Run from the repo root. Set PTBXL_ROOT first:  set PTBXL_ROOT=C:\path\to\ptb-xl

if "%PTBXL_ROOT%"=="" (
    echo WARNING: PTBXL_ROOT is not set. Using .\data\ptb-xl
)

echo [0/8] Installing dependencies ...
pip install -r requirements.txt --quiet || goto :error

for %%S in (00_signal_plots 01_clean_data 02_extract_features 03_classify_leads 04_visualize_results 06_shap_analysis 05_cnn_classify) do (
    echo Running %%S.py ...
    python %%S.py || goto :error
)
echo PIPELINE COMPLETE - results in outputs\
pause
exit /b 0

:error
echo ERROR: a step failed. See the message above.
pause
exit /b 1
