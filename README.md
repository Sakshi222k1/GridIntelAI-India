# India TAHR electricity demand forecasting
Python 3.11 or 3.12 recommended. In Anaconda Prompt, cd into this folder, then:
```
conda create -n india-energy python=3.11 -y
conda activate india-energy
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Select Synthetic demo first. For measured data download the workbook `January 2024- June 2025.xlsx` from https://data.mendeley.com/datasets/y58jknpgs8/2 (Grid-India data, CC BY 4.0). Inspect the workbook for the timestamp and actual demand MW columns for your chosen region; export them as CSV with headers `timestamp,demand_mw` (optional `temp` in Celsius). Use ISO timestamps such as 2024-01-01 00:00:00 for IST interval starts; verify source timezone and interval convention first. Do not use daily peak or energy totals. If 15-minute MW readings, average four complete readings per hour before export. No gaps or duplicates permitted. Select matching geography in the app. Weather is fetched from Open-Meteo unless temp is supplied. National weather uses Delhi as a proxy, not a national average. Regional weather uses representative cities. Historical replay hides final horizon of demand and uses observed weather; it is not live forecasting. Gemini key optional; enter in sidebar. Never commit keys.

Experiments:
```
python run_experiments.py --source synthetic --days 90 --origins 1 --fast
python run_experiments.py --source india --region INDIA --csv demand.csv --days 500 --origins 8 --fast
```
Remove --fast for 114 candidates. Outputs in results/. Coverage is empirical; CV errors also used for model selection, so bands are approximate, not guaranteed conformal coverage. Holdouts use observed weather. Indian holiday calendar is national, not state-specific. No measured Indian data or live API was tested in the build environment. Synthetic engine smoke test passed; UI and Gemini require local dependency installation and testing. The workbook schema was not inspected; manual column mapping is intentional.
