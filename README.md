# Intelligent Process Anomaly Detection & Resource Analytics

The Streamlit dashboard runs at http://localhost:8501 and calls the FastAPI backend at http://127.0.0.1:8000. Interactive API documentation is available at http://127.0.0.1:8000/docs. Use **Live monitoring** for psutil process telemetry and experimental alerts, **History** for locally stored host snapshots, and **Synthetic evaluation** for the PAD-Sim v1 benchmark. Live snapshots and synthetic artifacts have separate CSV exports. Alerts never change process state.

## Run in VS Code on Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
# Terminal 1
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
# Terminal 2
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

`setup.bat` installs and trains, and `dashboard.bat` starts Streamlit. `smoke_test.py` checks the trained artifacts, the API, and the dashboard.

## Presentation launch

In VS Code, choose **Launch presentation (API and GUI)** in Run and Debug. You can also run `backend.bat` and `dashboard.bat` in separate terminals. Open the dashboard and let two live snapshots run before switching to History. The Scoring demo sends editable example readings to the API. The trained models and benchmark artifacts can be reused for the presentation.

| API route | Purpose |
| --- | --- |
| GET /api/health | Check API and model availability |
| GET /api/live | Sample running processes and return scores |
| GET /api/history?hours=24 | Retrieve persistent host observations |
| GET /api/evaluation/summary | Retrieve synthetic benchmark statistics |
| POST /api/score | Score a batch of supplied readings |

The backend owns telemetry collection, SQLite writes, model inference, and access to synthetic artifacts. Streamlit sends HTTP requests and renders the response. Run `python smoke_test.py --full` with the backend running to verify the completed benchmark, API, and dashboard.

## Synthetic benchmark

The methodology in PBL_Report.docx determines the generator and experiment design. The pipeline generates 24,192 raw rows with duplicates, missing cells and invalid disk-read counters, then validates and deduplicates to 24,000 rows. It uses seed 2026, six process classes and five injected faults. The default benchmark uses ten stratified 60/20/20 partitions and five robustness seeds. Imputation, scaling and class baselines are fitted on training data. Model selection and F1 thresholds use validation data. The proposed classifier adds median/MAD deviations, regularized Mahalanobis distance, and an Isolation Forest score to the 14 base columns. XGBoost supplies exact Tree SHAP contributions on 2,000 held-out seed-0 rows.

Generated CSVs and model files live in `artifacts/`. The workspace run generated 1,477 anomalies (6.15%). The report lists 1,448. Dashboard figures come from the workspace artifacts. Tuning draws candidates from the report grids with the documented configuration included within the search budget. A quicker development run can use `train.py --seeds 1 --stress-seeds 1 --rounds 100`, which overwrites benchmark outputs with a reduced run.

## Live telemetry

Process CPU is reported as a percentage of one logical core and can exceed 100%. RAM is resident memory as a share of host RAM. I/O is derived from byte counter deltas in MB/s and may include cached or other platform-accounted I/O. Missing counters appear blank and are imputed for scoring. The synthetic model clips CPU at 400% when scoring. The displayed readings retain the measured values. Process class is inferred from the process name, and alert scores have no real-world calibration. Host-level CPU, RAM, thread counts, I/O and alert counts are recorded in `runtime/telemetry.sqlite3` while the Live page samples. Process names are shown in the live view and its export.
