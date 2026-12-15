import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def profile_data(df):
    return {"rows":len(df),"columns":len(df.columns),"missing":int(df.isna().sum().sum()),
        "duplicates":int(df.duplicated().sum()),"numeric":list(df.select_dtypes(include=np.number).columns),
        "categorical":list(df.select_dtypes(include=["object","category","bool"]).columns),
        "missing_cols":df.isna().sum().to_dict(),"memory":round(df.memory_usage(deep=True).sum()/1024**2,2)}

def _render(fig, height=340):
    fig.update_layout(height=height, autosize=True, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c5d5eb", size=11),
        margin=dict(l=48, r=24, t=55, b=65),
        xaxis=dict(automargin=True, gridcolor="rgba(140,170,210,.14)"),
        yaxis=dict(automargin=True, gridcolor="rgba(140,170,210,.14)"))
    return fig.to_html(full_html=False, include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False})

def build_dashboard_charts(df,stock=False):
    charts={}
    numeric=list(df.select_dtypes(include=np.number).columns)
    cats=list(df.select_dtypes(include=["object","category"]).columns)
    if stock and "Close" in df.columns:
        fig=go.Figure()
        fig.add_trace(go.Candlestick(x=df.iloc[:,0],open=df["Open"],high=df["High"],low=df["Low"],close=df["Close"],name="Price"))
        fig.update_layout(title="Market price · Candlestick",xaxis_rangeslider_visible=False,template="plotly_dark",height=430)
        charts["candlestick"]=_render(fig, 430 if stock else 340)
        if "Volume" in df:
            v=px.bar(df,x=df.columns[0],y="Volume",title="Trading volume",template="plotly_dark")
            charts["volume"]=_render(v, 280)
        return charts
    if numeric:
        c=numeric[0]
        fig=px.histogram(df,x=c,marginal="box",title=f"Distribution of {c}",template="plotly_dark")
        charts["distribution"]=_render(fig, 340)
        if len(numeric)>1:
            fig=px.scatter(df,x=numeric[0],y=numeric[1],color=cats[0] if cats else None,
                title=f"{numeric[0]} vs {numeric[1]}",template="plotly_dark")
            charts["relationship"]=_render(fig, 340)
    if cats:
        counts=df[cats[0]].astype(str).value_counts().head(12).rename_axis(cats[0]).reset_index(name="Records")
        fig=px.bar(counts,x=cats[0],y="Records",title=f"Top categories · {cats[0]}",template="plotly_dark")
        charts["categories"]=_render(fig, 340)
    date_col=next((c for c in df.columns if any(k in c.lower() for k in ["date","time","timestamp"])),None)
    if date_col and numeric:
        tmp=df[[date_col,numeric[0]]].copy(); tmp[date_col]=pd.to_datetime(tmp[date_col],errors="coerce")
        tmp=tmp.dropna().groupby(pd.Grouper(key=date_col,freq="MS"))[numeric[0]].sum().reset_index()
        if not tmp.empty:
            fig=px.area(tmp,x=date_col,y=numeric[0],title=f"Monthly trend · {numeric[0]}",template="plotly_dark")
            fig.update_traces(line=dict(width=3))
            charts["trend"]=_render(fig, 340)
    if len(numeric)>1:
        corr=df[numeric].corr(numeric_only=True)
        fig=px.imshow(corr,text_auto=".2f",aspect="auto",title="Feature correlation",template="plotly_dark",color_continuous_scale="Blues")
        charts["correlation"]=_render(fig, 340)
    return charts
