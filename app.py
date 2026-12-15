import os, io, uuid, warnings, json, re, requests
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
from werkzeug.utils import secure_filename
from analytics import profile_data, build_dashboard_charts
from ml_engine import train_model, predict_frame, forecast_timeseries, forecast_stock_prices, MODELS

warnings.filterwarnings("ignore")
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
app=Flask(__name__)
app.secret_key=os.environ.get("SECRET_KEY","replace-this-with-a-random-secret")
app.config["MAX_CONTENT_LENGTH"]=50*1024*1024
ALLOWED={"csv","xlsx","xls"}
DATASETS={}

def active_df():
    return DATASETS.get(session.get("dataset_key"))

def set_dataset(df,name):
    key=str(uuid.uuid4())
    DATASETS[key]=df.copy()
    session["dataset_key"]=key
    session["dataset_name"]=name
    return key

def read_tabular(file):
    ext=file.filename.rsplit(".",1)[-1].lower()
    if ext=="csv": return pd.read_csv(file)
    if ext in ("xlsx","xls"): return pd.read_excel(file)
    raise ValueError("Only CSV, XLSX and XLS files are supported.")

def demo_data():
    rng=np.random.default_rng(23); n=600
    dates=pd.date_range("2023-01-01",periods=n,freq="D")
    seasonal=1+0.18*np.sin(np.arange(n)*2*np.pi/7)
    units=rng.integers(3,35,n)
    price=rng.normal(155,25,n).clip(45)
    sales=units*price*seasonal
    return pd.DataFrame({"Date":dates,"Product":rng.choice(["Laptop","Phone","Tablet","Monitor","Accessory"],n),
        "Region":rng.choice(["North","South","East","West"],n),"Units_Sold":units,
        "Unit_Price":price.round(2),"Sales":sales.round(2),
        "Profit":(sales*rng.uniform(.08,.27,n)).round(2)})

@app.route("/")
def dashboard():
    df=active_df()
    if df is None:
        df=demo_data(); set_dataset(df,"Demo Business Dataset")
    prof=profile_data(df); charts=build_dashboard_charts(df)
    return render_template("dashboard.html",profile=prof,charts=charts,
        dataset_name=session.get("dataset_name","Demo Business Dataset"),
        preview=df.head(10).to_html(classes="data-table",index=False,border=0))

@app.post("/upload")
def upload():
    try:
        f=request.files.get("file")
        if not f or not f.filename: raise ValueError("Please choose a dataset.")
        ext=f.filename.rsplit(".",1)[-1].lower()
        if ext not in ALLOWED: raise ValueError("Supported formats: CSV, XLSX, XLS.")
        df=read_tabular(f)
        if df.empty: raise ValueError("The uploaded dataset is empty.")
        set_dataset(df,secure_filename(f.filename))
        flash(f"Imported {len(df):,} rows and {len(df.columns)} columns.","success")
    except Exception as e: flash(str(e),"error")
    return redirect(url_for("dashboard"))

def _read_remote_bytes(raw, filename_hint="", content_type=""):
    """Parse a downloaded tabular payload using its extension/content type."""
    hint=(filename_hint+" "+content_type).lower()
    if ".zip" in hint or raw[:4] == bytes((80, 75, 3, 4)):
        import zipfile
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            matches=[item for item in archive.infolist()
                     if not item.is_dir() and item.filename.lower().endswith((".csv",".xlsx",".xls",".json"))]
            if not matches: raise ValueError("ZIP archive contains no CSV, Excel or JSON dataset.")
            selected=max(matches,key=lambda item:item.file_size)
            if selected.file_size>app.config["MAX_CONTENT_LENGTH"]:
                raise ValueError("The selected file inside the ZIP exceeds the 50 MB import limit.")
            raw=archive.read(selected)
            filename_hint=selected.filename
            hint=filename_hint.lower()
    if ".xlsx" in hint or "spreadsheetml" in hint or "excel" in hint:
        frame=pd.read_excel(io.BytesIO(raw))
    elif ".xls" in hint:
        frame=pd.read_excel(io.BytesIO(raw))
    elif ".json" in hint or "json" in content_type.lower():
        payload=json.loads(raw.decode("utf-8-sig"))
        if isinstance(payload,dict):
            for key in ("data","results","records","items"):
                if key in payload and isinstance(payload[key],(list,dict)):
                    payload=payload[key]; break
        if isinstance(payload,dict): payload=[payload]
        if not isinstance(payload,list): raise ValueError("JSON must contain an object or a list of records.")
        frame=pd.json_normalize(payload)
    else:
        frame=None
        for encoding in ("utf-8-sig","utf-8","cp1252","latin1"):
            for separator in (None,",",";","\t","|"):
                try:
                    opts={"encoding":encoding,"on_bad_lines":"error"}
                    if separator is None: opts.update({"sep":None,"engine":"python"})
                    else: opts["sep"]=separator
                    candidate=pd.read_csv(io.BytesIO(raw),**opts)
                    if not candidate.empty and (frame is None or candidate.shape[1]>frame.shape[1]):
                        frame=candidate
                    if candidate.shape[1]>1: break
                except Exception:
                    pass
            if frame is not None and frame.shape[1]>1: break
        if frame is None:
            raise ValueError("Could not read this file as CSV, Excel or JSON.")
    if frame.empty or len(frame.columns)==0:
        raise ValueError("The downloaded dataset contains no tabular records.")
    return frame.dropna(axis=1,how="all")


def _load_kaggle_dataset(url):
    """Download a public Kaggle dataset page using kagglehub."""
    from urllib.parse import urlparse
    parsed=urlparse(url)
    parts=[p for p in parsed.path.strip("/").split("/") if p]
    if len(parts)<2 or parts[0].lower() not in ("datasets","c",""):
        raise ValueError("Use a Kaggle dataset page URL such as https://www.kaggle.com/datasets/owner/dataset-name.")
    if parts[0].lower()=="datasets":
        if len(parts)<3: raise ValueError("Kaggle URL must include the dataset owner and dataset name.")
        slug=f"{parts[1]}/{parts[2]}"
    else:
        slug="/".join(parts[:2])
    try:
        import kagglehub
    except ImportError as exc:
        raise ValueError("Kaggle dataset support needs kagglehub. Install the updated requirements.txt first.") from exc
    folder=kagglehub.dataset_download(slug)
    candidates=[]
    for current,_,files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".csv",".xlsx",".xls",".json")):
                full=os.path.join(current,name)
                candidates.append((os.path.getsize(full),full))
    if not candidates:
        raise ValueError("Kaggle dataset downloaded, but no CSV, Excel or JSON tabular file was found.")
    size,chosen=max(candidates)
    if size>app.config["MAX_CONTENT_LENGTH"]:
        raise ValueError("The selected Kaggle dataset file exceeds the 50 MB import limit.")
    ext=os.path.splitext(chosen)[1].lower()
    with open(chosen,"rb") as f: raw=f.read()
    return _read_remote_bytes(raw,os.path.basename(chosen),ext),slug


@app.post("/import-url")
def import_url():
    """Import direct tabular URLs plus public Kaggle, Google and GitHub dataset links."""
    try:
        from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
        url=request.form.get("url","").strip()
        parsed=urlparse(url)
        if parsed.scheme not in ("http","https") or not parsed.netloc:
            raise ValueError("Enter a valid public HTTP/HTTPS dataset URL.")
        host=(parsed.hostname or "").lower()
        if host in ("localhost","127.0.0.1","::1") or host.endswith((".local",".internal")):
            raise ValueError("Local/private network URLs are not supported.")

        # Public Kaggle dataset pages are not direct file links.
        if host in ("kaggle.com","www.kaggle.com") and "/datasets/" in parsed.path:
            df,slug=_load_kaggle_dataset(url)
            set_dataset(df,"Kaggle dataset · "+slug)
            flash(f"Imported Kaggle dataset {slug}: {len(df):,} rows × {len(df.columns)} columns.","success")
            return redirect(url_for("dashboard"))

        # Convert common sharing pages into actual file-export endpoints.
        if host in ("docs.google.com","sheets.google.com") and "/spreadsheets/d/" in parsed.path:
            match=re.search(r"/spreadsheets/d/([^/]+)",parsed.path)
            if match:
                gid=parse_qs(parsed.query).get("gid",["0"])[0]
                url=f"https://docs.google.com/spreadsheets/d/{match.group(1)}/export?format=csv&gid={gid}"
                parsed=urlparse(url); host=(parsed.hostname or "").lower()
        elif host in ("drive.google.com","docs.google.com") and ("/file/d/" in parsed.path or "id" in parse_qs(parsed.query)):
            match=re.search(r"/file/d/([^/]+)",parsed.path)
            file_id=match.group(1) if match else parse_qs(parsed.query).get("id",[None])[0]
            if file_id:
                url="https://drive.google.com/uc?export=download&id="+file_id
                parsed=urlparse(url); host=(parsed.hostname or "").lower()
        elif host=="github.com" and "/blob/" in parsed.path:
            url="https://raw.githubusercontent.com/"+parsed.path.split("/blob/",1)[0]+"/"+parsed.path.split("/blob/",1)[1]
            parsed=urlparse(url); host=(parsed.hostname or "").lower()

        response=requests.get(url,timeout=(10,60),stream=True,allow_redirects=True,
            headers={"User-Agent":"Mozilla/5.0 (compatible; SalesPredictAI/2.0)"})
        response.raise_for_status()
        final_host=(urlparse(response.url).hostname or "").lower()
        if final_host in ("localhost","127.0.0.1","::1") or final_host.endswith((".local",".internal")):
            raise ValueError("The download redirected to a local/private address, so it was blocked.")
        content_type=response.headers.get("Content-Type","").lower()
        disposition=response.headers.get("Content-Disposition","").lower()
        chunks=[]; total=0
        for chunk in response.iter_content(chunk_size=256*1024):
            if chunk:
                total+=len(chunk)
                if total>app.config["MAX_CONTENT_LENGTH"]:
                    raise ValueError("Remote dataset exceeds the 50 MB limit.")
                chunks.append(chunk)
        raw=b"".join(chunks)
        if not raw: raise ValueError("The URL returned an empty response.")
        sample=raw[:500].lstrip().lower()
        if "text/html" in content_type or sample.startswith((b"<!doctype html",b"<html")):
            raise ValueError("This link returned a webpage/login screen, not a downloadable dataset. Use a public download/export link.")
        path=urlparse(response.url).path.lower()
        hint=path+" "+disposition+" "+content_type
        df=_read_remote_bytes(raw,hint,content_type)
        name=os.path.basename(path) or host
        set_dataset(df,"Online dataset · "+name)
        flash(f"Fetched online dataset: {len(df):,} rows × {len(df.columns)} columns.","success")
    except Exception as e:
        flash(f"URL import failed: {e}","error")
    return redirect(url_for("dashboard"))

@app.route("/restore-demo")
def restore_demo():
    set_dataset(demo_data(),"Demo Business Dataset")
    flash("Demo dataset restored.","success")
    return redirect(url_for("dashboard"))

@app.route("/data")
def data_explorer():
    df=active_df()
    if df is None: return redirect(url_for("dashboard"))
    return render_template("data.html",profile=profile_data(df),preview=df.head(150).to_html(classes="data-table",index=False,border=0))

@app.route("/preprocessing",methods=["GET","POST"])
def preprocessing():
    df=active_df()
    if df is None: return redirect(url_for("dashboard"))
    if request.method=="POST":
        try:
            action=request.form.get("action")
            if action=="impute":
                for c in df.columns:
                    if df[c].isna().any():
                        if pd.api.types.is_numeric_dtype(df[c]): df[c]=df[c].fillna(df[c].median())
                        else: df[c]=df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else "Unknown")
            elif action=="drop_missing": df=df.dropna()
            elif action=="deduplicate": df=df.drop_duplicates()
            elif action=="outliers":
                for c in df.select_dtypes(include=np.number).columns:
                    q1,q3=df[c].quantile([.25,.75]); iqr=q3-q1
                    if pd.notna(iqr) and iqr>0: df[c]=df[c].clip(q1-1.5*iqr,q3+1.5*iqr)
            elif action=="encode":
                cols=list(df.select_dtypes(include=["object","category","bool"]).columns)
                if not cols: raise ValueError("No categorical columns found.")
                df=pd.get_dummies(df,columns=cols,dtype=int)
            elif action=="scale":
                cols=list(df.select_dtypes(include=np.number).columns)
                for c in cols:
                    lo,hi=df[c].min(),df[c].max()
                    if pd.notna(lo) and pd.notna(hi) and hi!=lo: df[c]=(df[c]-lo)/(hi-lo)
            elif action=="drop_columns":
                cols=request.form.getlist("columns")
                if not cols: raise ValueError("Select at least one column.")
                df=df.drop(columns=cols)
            else: raise ValueError("Unknown preprocessing operation.")
            set_dataset(df,session.get("dataset_name","Dataset")+" · processed")
            flash("Operation applied successfully to the active dataset.","success")
        except Exception as e: flash(f"Preprocessing error: {e}","error")
        return redirect(url_for("preprocessing"))
    return render_template("preprocessing.html",columns=list(df.columns),profile=profile_data(df))

@app.route("/ml",methods=["GET","POST"])
def ml_lab():
    df=active_df()
    if df is None: return redirect(url_for("dashboard"))
    result=None
    if request.method=="POST":
        try:
            result=train_model(df,request.form["target"],request.form.get("task","auto"),request.form.get("algorithm","random_forest"))
            session["model_id"]=result["model_id"]
            flash("Model trained and evaluated successfully.","success")
        except Exception as e: flash(f"Training failed: {e}","error")
    return render_template("ml.html",columns=list(df.columns),result=result)

@app.route("/predict",methods=["GET","POST"])
def prediction():
    result=None
    mid=session.get("model_id"); model=MODELS.get(mid)
    if request.method=="POST":
        try:
            if not model: raise ValueError("Train a model first. Models are cleared when the server restarts.")
            values={}
            for c in model["features"]:
                raw=request.form.get(c,"")
                if raw=="": values[c]=np.nan
                elif c in model["numeric_features"]: values[c]=float(raw)
                else: values[c]=raw
            result=predict_frame(mid,pd.DataFrame([values]))
        except Exception as e: flash(f"Prediction failed: {e}","error")
    return render_template("predict.html",model=model,result=result)

@app.post("/bulk-predict")
def bulk_predict():
    try:
        mid=session.get("model_id")
        if mid not in MODELS: raise ValueError("Train a model before bulk prediction.")
        f=request.files.get("file")
        if not f or not f.filename: raise ValueError("Choose a CSV or Excel file.")
        df=read_tabular(f)
        preds=predict_frame(mid,df)
        df[MODELS[mid]["target"]+"_prediction"]=preds["predictions"]
        out=io.BytesIO(); df.to_csv(out,index=False); out.seek(0)
        return send_file(out,mimetype="text/csv",as_attachment=True,download_name="bulk_predictions.csv")
    except Exception as e:
        flash(f"Bulk prediction failed: {e}","error")
        return redirect(url_for("prediction"))

@app.route("/forecast",methods=["GET","POST"])
def forecasting():
    df=active_df()
    if df is None: return redirect(url_for("dashboard"))
    date_cols=[c for c in df.columns if any(k in c.lower() for k in ["date","time","timestamp"])]
    numeric=list(df.select_dtypes(include=np.number).columns)
    result=None
    if request.method=="POST":
        try:
            result=forecast_timeseries(df,request.form["date_col"],request.form["target_col"],
                request.form.get("method","ARIMA"),int(request.form.get("periods",30)),
                int(request.form.get("p",1)),int(request.form.get("d",1)),int(request.form.get("q",1)),
                int(request.form.get("seasonal_period",7)))
        except Exception as e: flash(f"Forecast failed: {e}","error")
    return render_template("forecast.html",date_cols=date_cols,numeric=numeric,result=result)



def fetch_yahoo_history(ticker, period="1y"):
    """Fetch daily OHLCV data from Yahoo's chart endpoint with a browser-like User-Agent."""
    allowed_periods = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"}
    if period not in allowed_periods:
        period = "1y"

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
    }
    try:
        response = requests.get(
            url,
            params={"range": period, "interval": "1d", "events": "history"},
            headers=headers,
            timeout=(8, 25),
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Yahoo Finance se connection nahi ho saka. Internet/DNS check karein aur kuch dair baad dobara try karein."
        ) from exc

    if response.status_code == 429:
        raise RuntimeError(
            "Yahoo Finance ne temporary rate limit (HTTP 429) lagayi hai. "
            "Kuch minutes wait karein; bar-bar Fetch button na dabayein."
        )
    if response.status_code != 200:
        raise RuntimeError(f"Yahoo Finance returned HTTP {response.status_code}. Please try again later.")

    try:
        payload = response.json()
        result = payload["chart"]["result"]
        if not result:
            error = payload.get("chart", {}).get("error") or {}
            raise ValueError(error.get("description") or "No market data returned for this ticker.")
        item = result[0]
        timestamps = item.get("timestamp") or []
        quote = (item.get("indicators", {}).get("quote") or [{}])[0]
        if not timestamps:
            raise ValueError("Yahoo Finance returned no historical records for this ticker.")

        frame = pd.DataFrame({
            key.capitalize(): quote.get(key, [None] * len(timestamps))
            for key in ("open", "high", "low", "close", "volume")
        }, index=pd.to_datetime(timestamps, unit="s", utc=True))
        timezone = item.get("meta", {}).get("exchangeTimezoneName")
        if timezone:
            frame.index = frame.index.tz_convert(timezone)
        frame.index.name = "Date"
        frame = frame.dropna(subset=["Close"])
        if frame.empty:
            raise ValueError("No usable closing prices were returned. Check the ticker symbol.")
        return frame
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        if isinstance(exc, ValueError) and str(exc):
            raise RuntimeError(str(exc)) from exc
        raise RuntimeError("Yahoo Finance returned an unexpected data format.") from exc


@app.route("/stocks",methods=["GET","POST"])
def stocks():
    data=None; chart=None; forecast=None; forecast_plot=None
    ticker=request.values.get("ticker","AAPL").strip().upper()
    period=request.values.get("period","1y")
    if request.method=="POST" or request.args.get("ticker"):
        try:
            if not ticker.lstrip("^").replace(".","").replace("-","").isalnum():
                raise ValueError("Invalid ticker symbol.")
            # Yahoo Finance data is usually delayed; it is not an exchange-grade real-time feed.
            hist=fetch_yahoo_history(ticker, period=period)
            if hist.empty: raise ValueError("No market data returned. Check ticker, exchange suffix or provider availability.")
            hist=hist.dropna(subset=["Close"]).copy()
            hist.index=pd.to_datetime(hist.index).tz_localize(None)
            close=hist["Close"].astype(float)
            change=((close.iloc[-1]/close.iloc[0])-1)*100 if len(close)>1 else 0
            chart=build_dashboard_charts(hist.reset_index(),stock=True)
            data={"ticker":ticker,"last":round(float(close.iloc[-1]),2),"change":round(float(change),2),
                "high":round(float(hist["High"].max()),2),"low":round(float(hist["Low"].min()),2),
                "rows":len(hist),"history":hist.tail(12).reset_index().to_html(classes="data-table",index=False,border=0),
                "history_dates":[d.strftime("%Y-%m-%d") for d in hist.index[-180:]],
                "history_close":[round(float(v),4) for v in close.iloc[-180:]]}
            session["stock_last_ticker"]=ticker
            if request.form.get("action")=="forecast":
                method=request.form.get("method","ARIMA")
                periods=int(request.form.get("forecast_days",5))
                forecast=forecast_stock_prices(hist,periods=periods,method=method,
                    seasonal_period=int(request.form.get("seasonal_period",5)),
                    p=int(request.form.get("p",1)),d=int(request.form.get("d",1)),
                    q=int(request.form.get("q",1)),
                    auto_tune=request.form.get("tuning_mode","auto")=="auto")
                forecast_plot={"dates":data["history_dates"][-90:]+forecast["dates"],
                    "actual":data["history_close"][-90:]+[None]*len(forecast["dates"]),
                    "predicted":[None]*max(0,min(90,len(data["history_close"]))-1)+[data["history_close"][-1]]+forecast["values"]}
        except Exception as e:
            flash(f"Market analysis failed: {e}","error")
    return render_template("stocks.html",ticker=ticker,period=period,data=data,chart=chart,
        forecast=forecast,forecast_plot=forecast_plot)

@app.route("/export")
def export_data():
    df=active_df()
    if df is None: return redirect(url_for("dashboard"))
    buf=io.BytesIO(); df.to_csv(buf,index=False); buf.seek(0)
    return send_file(buf,mimetype="text/csv",as_attachment=True,download_name="salespredict_export.csv")

@app.errorhandler(413)
def file_too_large(e):
    flash("Upload exceeds the 50 MB limit.","error")
    return redirect(url_for("dashboard"))

@app.route("/health")
def health():
    return {"status":"ok","dataset_loaded":active_df() is not None,"models_in_memory":len(MODELS)}

if __name__=="__main__":
    app.run(debug=True)
