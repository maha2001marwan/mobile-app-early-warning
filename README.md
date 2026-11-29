# Rasd | رصد

**Mobile App Review Intelligence & Competitor Analysis**

Rasd is a Streamlit dashboard for analyzing Google Play reviews, comparing an app with its competitors, surfacing critical-review signals, and turning user feedback into product priorities.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white) ![Google Play](https://img.shields.io/badge/Data-Google%20Play-414141?logo=googleplay&logoColor=white)

## Application Preview

![Rasd application preview](assets/screenshots/app-preview.png)

The Arabic RTL interface guides users through selecting a country, searching for apps, choosing competitors, and reviewing the analysis. The image above shows the real application landing page; dashboards and reports appear after running an analysis.

## Key Features

- Search Google Play and select one primary app and two to four competitors.
- Collect and prepare available recent reviews for the selected country.
- Compare Logistic Regression and Random Forest using accuracy, precision, recall, and confusion matrices.
- Compare average ratings and the share of reviews classified as critical.
- Triage a new review with a model-estimated risk and follow-up suggestions.
- Review weekly complaint trends and see an early-warning signal when the configured threshold is met.
- Generate a structured Arabic executive report with Gemini when an API key is configured; otherwise, use the local summary.
- Download the executive report as a formatted Arabic PDF or TXT, and download cleaned review data as CSV.
- Read a practical summary at the end of each analysis tab.

Arabic reviews are requested for Saudi Arabia, the UAE, Egypt, Jordan, and Palestine when Google Play makes them available.

## Project Workflow

![Rasd analysis workflow](assets/pipeline.svg)

## Project Structure

The Streamlit interface and analysis workflow live in `app.py`; `report_export.py` builds the Arabic PDF download.

```text
mobile-app-early-warning/
├── app.py
├── report_export.py
├── requirements.txt
├── README.md
├── docs/
│   └── project-proposal.txt
├── tests/
│   └── test_report_export.py
└── assets/
    ├── architecture.svg
    ├── fonts/
    │   ├── NotoSansArabic-Bold.ttf
    │   ├── NotoSansArabic-Regular.ttf
    │   └── OFL.txt
    ├── pipeline.svg
    └── screenshots/
        └── app-preview.png
```

## Project Architecture

![Rasd project architecture](assets/architecture.svg)

The Streamlit app coordinates review retrieval and analysis. `report_export.py` shapes Arabic text and formats the PDF with an embedded Noto Sans Arabic font. Gemini is optional; the dashboard can still present its local summary without an API key.

## Technology Stack

| Area | Technology |
| --- | --- |
| Interface | Streamlit |
| Review collection | `google-play-scraper` |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Charts | Plotly |
| Optional AI reporting | Gemini via `google-genai` |
| PDF export | ReportLab, Arabic reshaping and bidirectional text |

## Machine Learning Approach

Reviews rated one or two stars are labeled critical; reviews rated three to five stars are labeled non-critical. Logistic Regression and Random Forest are evaluated on a train/test split. The model with the higher recall is selected (precision breaks ties), because failing to surface a critical complaint can be costly. Metrics depend on the collected sample and do not guarantee production reliability.

## Local Setup

### 1. Clone the repository

```powershell
git clone https://github.com/maha2001marwan/mobile-app-early-warning.git
cd mobile-app-early-warning
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure Gemini (optional)

To enable AI-assisted reporting, add your key to Streamlit secrets in `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-api-key"
```

Keep this file out of Git and configure the key using the hosting platform's secret manager when deploying. The key is optional; the application can display its local summary without it.

### 5. Run Rasd

```powershell
streamlit run app.py
```

## Deployment

Rasd can be deployed on [Streamlit Community Cloud](https://share.streamlit.io/). Create an app from this repository, select the deployment branch and `app.py` as the entry point, then add `GEMINI_API_KEY` under the app's **Secrets** settings if AI-assisted reporting is needed. Review the deployed app after publishing to confirm external review collection is available.

## Interpreting Results and Limitations

Rasd is an exploratory decision-support prototype. Results are based on the reviews successfully retrieved for the selected market and should be checked against the original reviews before making product decisions.

- Critical labels are derived from star ratings, not verified incident reports.
- Keyword features may miss alternate wording, misspellings, context, and languages.
- Model metrics and triage probabilities depend on the collected sample and evaluation split; predictions are estimates, not diagnoses.
- Weekly trends are calculated from the current collection and are not a persistent historical record across runs.
- Early-warning changes are signals for review, not statistical proof or evidence of causation.
- Gemini suggestions are generated from supplied summaries and a limited review sample; they do not confirm technical faults.
- Google Play collection and Gemini reporting rely on external services and network availability.
- Arabic review availability in Palestine and other supported markets depends on Google Play's returned results.

## Security

- Never hard-code or commit API keys.
- Use Streamlit secrets locally and the hosting provider's secret manager in deployment.
- Avoid supplying confidential information to external services.

## Credits

Rasd was developed as a Data Science and AI Applications project. Google Play review retrieval and optional Gemini reporting depend on external services.

**Rasd — turning app reviews into clearer product priorities.**
