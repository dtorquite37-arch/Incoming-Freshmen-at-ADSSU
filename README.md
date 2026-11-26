# Freshman Program Advisor (ADSSU) - Capstone 1 prototype

College Program Recommendation and Student Profile Pattern Mining Using Association Rule Mining with an
Interactive Decision Support Dashboard for Incoming Freshmen at ADSSU.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (6 required modules) |
| `rules_engine.py` | Apriori, rule generation, advisor, hold-out validation |
| `report.py` | PDF report builder |
| `requirements.txt` | Python libraries for Streamlit Community Cloud |
| `data/adssu_freshman_mock_dataset_cleaned.csv` | MOCK (synthetic) data, 1,005 rows x 25 columns |

## Run on your computer
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a GitHub repository and upload every file in this folder (keep the `data` folder).
2. Go to Streamlit Community Cloud, sign in with GitHub, click **Create app**.
3. Choose the repository, the branch, and `app.py` as the main file.
4. Under advanced settings, pick the same Python version you used locally.
5. Click **Deploy**. The first build takes a few minutes.

## Data privacy
- The included CSV is synthetic. Do NOT upload real student records to a public GitHub repository.
- For real ADSSU data, get written permission first (Data Privacy Act of 2012), anonymize the records,
  and either use a private repository or use the sidebar option "Upload my own CSV" so the data is not stored in the repo.
- Required columns for an uploaded CSV are listed in `REQUIRED` at the top of `app.py`.

## Notes
- Rules show association, not causation. Recommendations are advisory.
- Replace the mock program names with ADSSU's real program list when real data is available.
