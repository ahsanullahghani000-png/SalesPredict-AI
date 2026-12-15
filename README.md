# SalesPredict AI — Professional Flask Part 2

## Included
- Premium responsive dashboard based on the user's supplied visual reference, including persistent dark/light theme toggle.
- CSV, XLSX and XLS upload; direct public CSV/Excel URL import.
- Automatic data profiling and interactive Plotly analytics.
- Preprocessing actions: imputation, missing-row removal, duplicate removal, IQR outlier clipping, one-hot encoding, min-max scaling and column removal.
- ML pipelines: Random Forest, Extra Trees, Gradient Boosting; classification and regression; holdout evaluation.
- Single-row and bulk CSV/Excel prediction.
- Statistical time-series forecasting: ARIMA, SARIMA and baseline benchmark, chronological holdout evaluation, forecast table/chart.
- Stock market history retrieval by ticker using yfinance, candlestick and volume visualization.

## Windows setup
Open PowerShell in this folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
Visit http://127.0.0.1:5000

## Notes
- Use public direct links to CSV/Excel files for URL import; ordinary HTML pages are not data files.
- Market history is provided by Yahoo Finance through yfinance. Availability, delays, symbols, exchange suffixes, rate limits and provider terms may vary. No API key is bundled.
- ARIMA/SARIMA use statsmodels and need a date column, numeric target, regular-ish time frequency and at least 24 valid observations. SARIMA seasonal period must match the data's seasonality (e.g. 7 for daily weekly seasonality). Small datasets can produce unstable fits.
- Forecasts are statistical estimates, not financial advice or guaranteed outcomes.
- Uploaded data and models are held in server memory. Restarting Flask clears them. This is a single-user educational project, not production hardened.
- Before public deployment add authentication, CSRF protection, persistent database/model storage, job queue, strict URL allowlists/SSRF protection, upload scanning, rate limiting, secret management and production WSGI hosting.
- Plotly and Google Fonts use CDN/network access for rendering.


## Stock market forecasting and chart fixes (upgrade)

- Dashboard charts share a locally bundled Plotly JavaScript library (`static/plotly.min.js`), so charts do not need a Plotly CDN request.
- Chart containers now use responsive sizing and explicit heights to prevent labels and plots from collapsing into each other.
- Market Analytics can fetch ticker history through `yfinance` and train ARIMA, SARIMA, or a naive benchmark on that ticker's historical `Close` series.
- Stock forecasts are evaluated on a chronological holdout using MAE and RMSE, then the selected model is refit on the full history for the requested 5–30 future weekdays. Exchange holidays are not modeled.
- Yahoo Finance data may be delayed, rate-limited, or unavailable. This is not a guaranteed live exchange feed.
- No model can guarantee 90%+ stock prediction accuracy. The app reports measured holdout errors rather than fabricating an accuracy score.

### Windows setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. For market data, an internet connection and a supported ticker symbol are required.


## Latest requested enhancements
- Online URL import supports public CSV, Excel and JSON files, including extensionless JSON/CSV API endpoints and common JSON envelopes (`data`, `results`, `records`, `items`). Downloads are limited to 50 MB and use request timeouts.
- Stock forecasting offers manual ARIMA p/d/q parameters and AI-assisted grid search across several ARIMA/SARIMA configurations. Candidates are compared on a chronological holdout; the lowest-RMSE candidate is selected and shown in a comparison table.
- Existing dashboard pages, upload flow, preprocessing, supervised ML, predictions, charts and theme controls are retained.
- URL import works with public, directly accessible tabular endpoints; login-protected, private-network, HTML-only and provider-specific endpoints may require a dedicated connector or API authentication.
- Auto-tuning is model selection, not a guarantee of profitable or highly accurate stock forecasts. Use holdout MAE/RMSE and paper-test results; no 90% accuracy promise is made.


### CSV URL import compatibility fix
- CSV importer now tries UTF-8 BOM, UTF-8, Windows-1252 and Latin-1 encodings and detects comma, semicolon, tab and pipe separators.
- Common Google Sheets share URLs are converted to CSV export links.
- HTML/login pages are detected and reported with a clearer message.


## Online dataset imports (updated)

The Overview page's **Connect data URL** form accepts public downloadable tabular data:
- Kaggle dataset pages (`https://www.kaggle.com/datasets/owner/dataset-name`) through `kagglehub`.
- Public Google Sheets share links and public Google Drive file links.
- GitHub file links using the `/blob/` URL form (converted to `raw.githubusercontent.com`).
- Direct public CSV, Excel (`.xlsx` / `.xls`), JSON and ZIP download URLs. ZIP archives are scanned for a tabular file and the largest supported file is selected.

Install the updated dependencies with `pip install -r requirements.txt`, then restart the Flask app. Kaggle datasets that require account approval or private access still need the appropriate Kaggle credentials and permissions. Google Sheets/Drive files must be publicly accessible or shared so the server can download them. A Google Dataset Search result page or an arbitrary webpage is not itself a dataset file; use the actual provider download/export link.

The remote importer has a 50 MB limit for the selected tabular file. Imported data becomes the active in-memory dataset for Data Explorer, preprocessing, model training and forecasting.
