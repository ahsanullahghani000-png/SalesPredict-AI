import uuid
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier,GradientBoostingRegressor,GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,mean_absolute_error,mean_squared_error,r2_score
MODELS={}

def train_model(df,target,task="auto",algorithm="random_forest"):
    if target not in df: raise ValueError("Selected target column does not exist.")
    data=df.dropna(subset=[target]).copy()
    if len(data)<12: raise ValueError("At least 12 valid target records are recommended.")
    X=data.drop(columns=[target]); y=data[target]
    if X.empty: raise ValueError("Add at least one feature column besides the target.")
    if task=="auto": task="classification" if (not pd.api.types.is_numeric_dtype(y) or y.nunique()<=12) else "regression"
    if task=="classification" and y.nunique()<2: raise ValueError("Classification requires at least two target classes.")
    if task not in ("classification","regression"): raise ValueError("Choose a valid task.")
    numeric=list(X.select_dtypes(include=np.number).columns)
    categorical=[c for c in X.columns if c not in numeric]
    transformers=[]
    if numeric: transformers.append(("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric))
    if categorical: transformers.append(("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    prep=ColumnTransformer(transformers)
    models={
      ("regression","random_forest"):RandomForestRegressor(n_estimators=220,random_state=42,n_jobs=-1),
      ("regression","extra_trees"):ExtraTreesRegressor(n_estimators=220,random_state=42,n_jobs=-1),
      ("regression","gradient_boosting"):GradientBoostingRegressor(random_state=42),
      ("classification","random_forest"):RandomForestClassifier(n_estimators=220,random_state=42,n_jobs=-1,class_weight="balanced"),
      ("classification","extra_trees"):ExtraTreesClassifier(n_estimators=220,random_state=42,n_jobs=-1,class_weight="balanced"),
      ("classification","gradient_boosting"):GradientBoostingClassifier(random_state=42)}
    estimator=models.get((task,algorithm))
    if estimator is None: raise ValueError("Unsupported model for selected task.")
    strat=y if task=="classification" and y.value_counts().min()>=2 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=strat)
    pipe=Pipeline([("preprocessor",prep),("estimator",estimator)])
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    if task=="classification":
        metrics={"Accuracy":round(accuracy_score(yte,pred),4),"Precision (weighted)":round(precision_score(yte,pred,average="weighted",zero_division=0),4),
                 "Recall (weighted)":round(recall_score(yte,pred,average="weighted",zero_division=0),4),"F1 (weighted)":round(f1_score(yte,pred,average="weighted",zero_division=0),4)}
    else:
        metrics={"MAE":round(mean_absolute_error(yte,pred),4),"RMSE":round(mean_squared_error(yte,pred)**.5,4),"R²":round(r2_score(yte,pred),4)}
    mid=str(uuid.uuid4())
    MODELS[mid]={"pipeline":pipe,"features":list(X.columns),"numeric_features":numeric,"target":target,"task":task,"metrics":metrics}
    return {"model_id":mid,"task":task,"target":target,"algorithm":algorithm,"metrics":metrics,
        "train_rows":len(Xtr),"test_rows":len(Xte),"feature_count":len(X.columns)}

def predict_frame(model_id,frame):
    model=MODELS[model_id]
    missing=[c for c in model["features"] if c not in frame.columns]
    if missing: raise ValueError("Prediction file/form is missing required features: "+", ".join(missing))
    X=frame[model["features"]].copy()
    for c in model["numeric_features"]: X[c]=pd.to_numeric(X[c],errors="coerce")
    values=model["pipeline"].predict(X)
    return {"target":model["target"],"predictions":values.tolist()}

def forecast_timeseries(df,date_col,target_col,method="ARIMA",periods=30,p=1,d=1,q=1,seasonal_period=7):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    if date_col not in df or target_col not in df: raise ValueError("Choose valid date and target columns.")
    if periods<1 or periods>365: raise ValueError("Forecast horizon must be from 1 to 365.")
    if min(p,d,q)<0 or max(p,d,q)>5: raise ValueError("ARIMA p, d and q values must be between 0 and 5.")
    if seasonal_period<2 or seasonal_period>365: raise ValueError("Seasonal period must be between 2 and 365.")
    data=df[[date_col,target_col]].copy()
    data[date_col]=pd.to_datetime(data[date_col],errors="coerce")
    data[target_col]=pd.to_numeric(data[target_col],errors="coerce")
    data=data.dropna().sort_values(date_col)
    if len(data)<24: raise ValueError("ARIMA/SARIMA needs at least 24 valid observations; more data is recommended.")
    data=data.groupby(date_col)[target_col].mean().to_frame()
    freq=pd.infer_freq(data.index)
    if not freq:
        delta=data.index.to_series().diff().dropna().median()
        freq="D" if pd.isna(delta) or delta<=pd.Timedelta(days=1) else ("W" if delta<=pd.Timedelta(days=8) else "MS")
    series=data[target_col].asfreq(freq).interpolate().ffill().bfill()
    if len(series)<24: raise ValueError("Not enough observations after date-frequency alignment.")
    test_n=max(3,min(periods,len(series)//5))
    train=series.iloc[:-test_n]; test=series.iloc[-test_n:]
    order=(p,d,q)
    if method=="SARIMA":
        model=SARIMAX(train,order=order,seasonal_order=(1,1,1,seasonal_period),
                      enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
    elif method=="ARIMA":
        model=ARIMA(train,order=order).fit()
    elif method=="Baseline":
        pred=np.repeat(float(train.tail(min(7,len(train))).mean()),len(test))
        future=np.repeat(float(series.tail(min(7,len(series))).mean()),periods)
        forecast_values=future
        from sklearn.metrics import mean_absolute_error,mean_squared_error
        mae=float(mean_absolute_error(test,pred)); rmse=float(mean_squared_error(test,pred)**.5)
        dates=pd.date_range(series.index[-1],periods=periods+1,freq=freq)[1:]
        return {"method":method,"dates":[x.strftime("%Y-%m-%d") for x in dates],
          "values":[round(float(x),3) for x in forecast_values],"mae":round(mae,3),"rmse":round(rmse,3),
          "observations":len(series),"frequency":freq,"note":"Baseline benchmark; not an investment signal."}
    else: raise ValueError("Choose ARIMA, SARIMA or Baseline.")
    test_pred=model.forecast(steps=len(test))
    from sklearn.metrics import mean_absolute_error,mean_squared_error
    mae=float(mean_absolute_error(test,test_pred)); rmse=float(mean_squared_error(test,test_pred)**.5)
    # Refit selected specification on all available history for future forecast.
    if method=="SARIMA":
        final=SARIMAX(series,order=order,seasonal_order=(1,1,1,seasonal_period),
                      enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
    else: final=ARIMA(series,order=order).fit()
    values=final.forecast(steps=periods)
    dates=pd.date_range(series.index[-1],periods=periods+1,freq=freq)[1:]
    return {"method":method,"dates":[x.strftime("%Y-%m-%d") for x in dates],
      "values":[round(float(x),3) for x in values],"mae":round(mae,3),"rmse":round(rmse,3),
      "observations":len(series),"frequency":freq,"note":"Metrics are from a chronological holdout; forecast is an estimate, not a guarantee."}


def forecast_stock_prices(history, periods=5, method="ARIMA", seasonal_period=5,
                         p=1, d=1, q=1, auto_tune=False):
    """Chronological holdout evaluation plus manual or grid-searched ARIMA/SARIMA forecast."""
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    if "Close" not in history.columns:
        raise ValueError("The market provider did not return a Close price column.")
    periods=int(periods)
    if not 1 <= periods <= 30:
        raise ValueError("Choose between 1 and 30 future trading days.")
    close=pd.to_numeric(history["Close"],errors="coerce").dropna().astype(float)
    close=close[~close.index.duplicated(keep="last")].sort_index()
    if len(close)<40:
        raise ValueError("At least 40 historical closing prices are required. Choose 6mo or 1y history.")
    seasonal_period=int(seasonal_period)
    if not 2 <= seasonal_period <= 20:
        raise ValueError("Seasonal period must be between 2 and 20 trading sessions.")
    test_n=max(5,min(20,len(close)//5))
    train,test=close.iloc[:-test_n],close.iloc[-test_n:]

    def fit_forecast(series, steps, order, seasonal_order=None):
        if method=="ARIMA":
            fitted=ARIMA(series,order=order,enforce_stationarity=False,
                          enforce_invertibility=False).fit()
        elif method=="SARIMA":
            fitted=SARIMAX(series,order=order,seasonal_order=seasonal_order,
                           enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
        elif method=="Naive":
            return pd.Series([float(series.iloc[-1])]*steps)
        else:
            raise ValueError("Choose ARIMA, SARIMA or Naive.")
        return fitted.forecast(steps=steps)

    if method=="Naive":
        candidates=[{"order":None,"seasonal_order":None}]
    elif auto_tune:
        orders=[(0,1,1),(1,1,0),(1,1,1),(2,1,1),(1,1,2),(2,1,2)]
        if method=="SARIMA":
            if len(train)<max(40,seasonal_period*5):
                raise ValueError(f"SARIMA auto-tuning needs at least {max(40,seasonal_period*5)} training observations.")
            candidates=[{"order":o,"seasonal_order":(1,1,1,seasonal_period)} for o in orders[:4]]
            candidates += [{"order":(1,1,1),"seasonal_order":(0,1,1,seasonal_period)},
                           {"order":(1,1,1),"seasonal_order":(1,1,0,seasonal_period)}]
        else:
            candidates=[{"order":o,"seasonal_order":None} for o in orders]
    else:
        if min(int(p),int(d),int(q))<0 or max(int(p),int(d),int(q))>5:
            raise ValueError("Manual ARIMA p, d and q values must be between 0 and 5.")
        order=(int(p),int(d),int(q))
        seasonal=(1,1,1,seasonal_period) if method=="SARIMA" else None
        candidates=[{"order":order,"seasonal_order":seasonal}]

    scored=[]
    for candidate in candidates:
        try:
            pred=fit_forecast(train,len(test),candidate["order"],candidate["seasonal_order"])
            mae=float(mean_absolute_error(test,np.asarray(pred)))
            rmse=float(mean_squared_error(test,np.asarray(pred))**0.5)
            scored.append({**candidate,"mae":mae,"rmse":rmse})
        except Exception as exc:
            # Some combinations do not converge for a particular ticker; keep trying.
            continue
    if not scored:
        raise ValueError("No candidate model fitted successfully. Try a longer history, ARIMA, or a different seasonal period.")
    best=min(scored,key=lambda item:item["rmse"])
    chosen_order=best["order"]
    chosen_seasonal=best["seasonal_order"]
    if method=="Naive":
        future=fit_forecast(close,periods,None,None)
    else:
        future=fit_forecast(close,periods,chosen_order,chosen_seasonal)
    future_dates=pd.bdate_range(pd.Timestamp(close.index[-1])+pd.offsets.BDay(1),periods=periods)
    candidate_rows=[]
    for item in sorted(scored,key=lambda x:x["rmse"]):
        candidate_rows.append({
            "model":method,
            "order":str(item["order"]),
            "seasonal_order":str(item["seasonal_order"]) if item["seasonal_order"] else "—",
            "mae":round(item["mae"],4),
            "rmse":round(item["rmse"],4)
        })
    return {"method":method,"periods":periods,"observations":len(close),
        "mae":round(best["mae"],4),"rmse":round(best["rmse"],4),
        "dates":[d.strftime("%Y-%m-%d") for d in future_dates],
        "values":[round(float(v),4) for v in np.asarray(future)],
        "last_close":round(float(close.iloc[-1]),4),
        "order":str(chosen_order) if chosen_order else "Naive",
        "seasonal_order":str(chosen_seasonal) if chosen_seasonal else "—",
        "tuning_mode":"AI-assisted grid search" if auto_tune else "Manual configuration",
        "candidates":candidate_rows,
        "note":"Best configuration is selected by lowest chronological holdout RMSE. This is a statistical estimate, not a guaranteed price or investment signal."}

