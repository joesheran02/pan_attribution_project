import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PAN · Attrition Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
  --red:#FA4D1E; --orange:#FF6B35; --dark:#080C14; --card:#0F1623;
  --card2:#141E2E; --border:#1E2D42; --text:#E2EAF4; --muted:#5A7394;
  --green:#0FD47B; --yellow:#FFB547; --blue:#3B9EFF; --radius:14px;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif !important;background-color:var(--dark) !important;color:var(--text) !important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:1.2rem 2rem 3rem !important;max-width:1700px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#080C14 0%,#0A1220 100%) !important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text) !important;}

.kpi-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:1.3rem 1.5rem 1.1rem;position:relative;overflow:hidden;transition:transform .18s,box-shadow .18s;}
.kpi-card:hover{transform:translateY(-3px);box-shadow:0 10px 36px rgba(0,0,0,.5);}
.kpi-card::after{content:'';position:absolute;bottom:0;left:0;right:0;height:3px;}
.kpi-card.c-red::after{background:linear-gradient(90deg,var(--red),var(--orange));}
.kpi-card.c-green::after{background:var(--green);}
.kpi-card.c-blue::after{background:var(--blue);}
.kpi-card.c-yellow::after{background:var(--yellow);}
.kpi-card.c-orange::after{background:var(--orange);}
.kpi-card.c-muted::after{background:var(--muted);}
.kpi-label{font-size:.7rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:.5rem;}
.kpi-value{font-size:2.1rem;font-weight:700;line-height:1;font-family:'Syne',sans-serif;color:var(--text);}
.kpi-suffix{font-size:1rem;font-weight:400;color:var(--muted);}
.kpi-sub{font-size:.75rem;margin-top:.4rem;color:var(--muted);}

.sec-head{font-family:'Syne',sans-serif;font-size:1.15rem;font-weight:700;color:var(--text);margin-bottom:.9rem;display:flex;align-items:center;gap:.5rem;}
.sec-head .pill{font-family:'DM Sans',sans-serif;font-size:.6rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;background:rgba(250,77,30,.15);color:var(--red);border:1px solid rgba(250,77,30,.3);padding:.15rem .55rem;border-radius:20px;}

.rb-high{background:rgba(239,68,68,.15);color:#FCA5A5;border:1px solid rgba(239,68,68,.3);padding:.18rem .65rem;border-radius:20px;font-size:.73rem;font-weight:600;}
.rb-medium{background:rgba(255,181,71,.12);color:#FFB547;border:1px solid rgba(255,181,71,.3);padding:.18rem .65rem;border-radius:20px;font-size:.73rem;font-weight:600;}
.rb-low{background:rgba(15,212,123,.12);color:#0FD47B;border:1px solid rgba(15,212,123,.3);padding:.18rem .65rem;border-radius:20px;font-size:.73rem;font-weight:600;}

.stTabs [data-baseweb="tab-list"]{background:var(--card) !important;border-radius:10px !important;border:1px solid var(--border) !important;padding:.25rem !important;gap:.15rem !important;}
.stTabs [data-baseweb="tab"]{background:transparent !important;border-radius:7px !important;color:var(--muted) !important;font-weight:600 !important;font-size:.85rem !important;padding:.45rem 1rem !important;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,var(--red),var(--orange)) !important;color:#fff !important;}

.stSelectbox>div>div,.stMultiSelect>div>div,.stTextInput>div>div{background:var(--card2) !important;border:1px solid var(--border) !important;border-radius:8px !important;color:var(--text) !important;}
.stButton>button{background:linear-gradient(135deg,var(--red),var(--orange)) !important;color:#fff !important;border:none !important;border-radius:9px !important;font-weight:600 !important;padding:.55rem 1.5rem !important;transition:opacity .2s !important;}
.stButton>button:hover{opacity:.85 !important;}

.banner{background:linear-gradient(135deg,rgba(250,77,30,.1),rgba(59,158,255,.06));border:1px solid rgba(250,77,30,.2);border-radius:var(--radius);padding:.9rem 1.3rem;margin-bottom:1.4rem;font-size:.88rem;color:var(--text);}
.stDataFrame{border-radius:var(--radius) !important;overflow:hidden;}
.pbar-wrap{background:var(--border);border-radius:99px;height:7px;overflow:hidden;margin:.3rem 0;}
.pbar-fill{height:100%;border-radius:99px;}
.mini-stat{display:flex;justify-content:space-between;padding:.35rem 0;border-bottom:1px solid var(--border);font-size:.84rem;}
.mini-label{color:var(--muted);}
.mini-val{font-weight:600;color:var(--text);}
.driver{display:flex;align-items:center;gap:.5rem;margin:.28rem 0;font-size:.82rem;}
.driver-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0;}
.grad-divider{height:1px;background:linear-gradient(90deg,var(--red),transparent);margin:1.2rem 0;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  CONSTANTS & HELPERS
# ─────────────────────────────────────────────────────────────
LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#9AAFC4"),
    margin=dict(t=36, b=16, l=10, r=10),
    xaxis=dict(showgrid=False, zeroline=False, color="#5A7394"),
    yaxis=dict(gridcolor="#1E2D42", zeroline=False, color="#5A7394"),
)
RISK_COL = {"High":"#EF4444","Medium":"#FFB547","Low":"#0FD47B"}

def hex_rgba(h, a=0.15):
    h = h.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{a})"

def kpi(label, value, sub="", color="c-red", suffix=""):
    return (f'<div class="kpi-card {color}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}<span class="kpi-suffix">{suffix}</span></div>'
            f'<div class="kpi-sub">{sub}</div></div>')

def pbar(pct, color="#FA4D1E"):
    return (f'<div class="pbar-wrap">'
            f'<div class="pbar-fill" style="width:{min(pct,100):.1f}%;background:{color};"></div></div>')

def rb(risk):
    return f'<span class="rb-{risk.lower()}">{risk} Risk</span>'

def sec(icon, title, tag=""):
    p = f'<span class="pill">{tag}</span>' if tag else ""
    return f'<div class="sec-head">{icon} {title} {p}</div>'

# ─────────────────────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    filename = "Palo_Alto_Networks.csv"
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
        os.path.join(os.getcwd(), filename),
        filename,
    ]
    csv_path = next((p for p in candidates if os.path.isfile(p)), None)
    if csv_path is None:
        st.error(
            "**CSV file not found.** Place `Palo_Alto_Networks.csv` in the same "
            "folder as `app.py` and restart.\n\nSearched in:\n" +
            "\n".join(f"- `{p}`" for p in candidates)
        )
        st.stop()
    df = pd.read_csv(csv_path)
    df["OverTime"] = df["OverTime"].map({"Yes":1,"No":0}).fillna(0).astype(int)
    df.insert(0, "EmployeeID", [f"EMP{1000+i}" for i in range(len(df))])
    return df

# ─────────────────────────────────────────────────────────────
#  ML PIPELINE
# ─────────────────────────────────────────────────────────────
NUMERIC_FEATS = [
    "Age","OverTime","EnvironmentSatisfaction","JobSatisfaction","WorkLifeBalance",
    "JobInvolvement","RelationshipSatisfaction","DistanceFromHome","NumCompaniesWorked",
    "StockOptionLevel","MonthlyIncome","JobLevel","YearsAtCompany","YearsInCurrentRole",
    "YearsSinceLastPromotion","TotalWorkingYears","TrainingTimesLastYear",
    "PercentSalaryHike","HourlyRate","DailyRate",
]
CAT_FEATS = ["Department","BusinessTravel","MaritalStatus","Gender","JobRole","EducationField"]

@st.cache_resource
def train(_df):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                                  recall_score, accuracy_score, confusion_matrix)

    df = _df.copy()
    le = LabelEncoder()
    extra = []
    for col in CAT_FEATS:
        if col in df.columns:
            df[col+"_enc"] = le.fit_transform(df[col].astype(str))
            extra.append(col+"_enc")

    feat_cols = [f for f in NUMERIC_FEATS if f in df.columns] + extra
    X = df[feat_cols].fillna(0)
    y = df["Attrition"]

    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    Xte_s = sc.transform(X_te)

    models = {
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200,learning_rate=.07,max_depth=4,random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200,max_depth=8,class_weight="balanced",random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42),
    }

    results, best_auc, best_name, best_model = {}, 0, "", None
    for name, m in models.items():
        m.fit(Xtr_s, y_tr)
        proba = m.predict_proba(Xte_s)[:,1]
        pred  = m.predict(Xte_s)
        auc   = roc_auc_score(y_te, proba)
        results[name] = {
            "AUC":       round(auc,4),
            "Accuracy":  round(accuracy_score(y_te,pred),4),
            "Precision": round(precision_score(y_te,pred,zero_division=0),4),
            "Recall":    round(recall_score(y_te,pred,zero_division=0),4),
            "F1":        round(f1_score(y_te,pred,zero_division=0),4),
            "CM":        confusion_matrix(y_te,pred).tolist(),
        }
        if auc > best_auc:
            best_auc, best_name, best_model = auc, name, m

    probs_all = best_model.predict_proba(sc.transform(df[feat_cols].fillna(0)))[:,1]
    fi_vals   = (best_model.feature_importances_
                 if hasattr(best_model,"feature_importances_")
                 else np.abs(best_model.coef_[0]))
    fi = (pd.DataFrame({"Feature":feat_cols,"Importance":fi_vals})
            .sort_values("Importance",ascending=False)
            .head(12).reset_index(drop=True))

    return {"probs":probs_all,"feat_cols":feat_cols,"results":results,
            "best_name":best_name,"best_model":best_model,"scaler":sc,"fi":fi}

# ─────────────────────────────────────────────────────────────
#  BOOT
# ─────────────────────────────────────────────────────────────
df_raw = load_data()
with st.spinner("🤖  Training ML models on Palo Alto Networks data…"):
    pipe = train(df_raw)

df = df_raw.copy()
df["AttritionProb"] = pipe["probs"]
df["RiskCategory"]  = pd.cut(df["AttritionProb"],bins=[0,.30,.60,1.0],labels=["Low","Medium","High"])

# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:.8rem 0 1.4rem;">
      <div style="font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:800;color:#FA4D1E;">🛡️ PAN Attrition</div>
      <div style="font-size:.7rem;color:#3A4F66;margin-top:.2rem;">Intelligence Platform · 2025</div>
    </div>""", unsafe_allow_html=True)

    page = st.radio("Navigation",[
        "📊 Executive Dashboard",
        "🔍 Employee Risk Profiles",
        "🏢 Department Analytics",
        "🤖 Model Intelligence",
        "🔮 What-If Simulator",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Filters**")
    all_depts   = sorted(df["Department"].dropna().unique().tolist())
    dept_filter = st.multiselect("Department", all_depts, default=all_depts)
    risk_filter = st.multiselect("Risk Level",["High","Medium","Low"],default=["High","Medium","Low"])
    risk_thresh = st.slider("High-Risk Threshold",0.40,0.90,0.60,0.05,format="%.2f")

    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:.72rem;color:#3A4F66;line-height:1.8;">
      Dataset: <strong style="color:#5A7394">1,470 employees</strong><br>
      Attrition rate: <strong style="color:#FA4D1E">16.1%</strong><br>
      Best model: <strong style="color:#5A7394">{pipe['best_name']}</strong><br>
      AUC: <strong style="color:#FA4D1E">{pipe['results'][pipe['best_name']]['AUC']}</strong>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  APPLY FILTERS
# ─────────────────────────────────────────────────────────────
fdf = df[df["Department"].isin(dept_filter) & df["RiskCategory"].isin(risk_filter)].copy()

# ═════════════════════════════════════════════════════════════
#  PAGE 1 — EXECUTIVE DASHBOARD
# ═════════════════════════════════════════════════════════════
if page == "📊 Executive Dashboard":
    st.markdown(sec("📊","Executive Dashboard","LIVE"), unsafe_allow_html=True)

    total=len(df); hi=int((df["RiskCategory"]=="High").sum())
    med_r=int((df["RiskCategory"]=="Medium").sum())
    att_rate=df["Attrition"].mean()*100
    best_auc=pipe["results"][pipe["best_name"]]["AUC"]

    c1,c2,c3,c4,c5 = st.columns(5)
    for col,(lbl,val,sub,color,sfx) in zip([c1,c2,c3,c4,c5],[
        ("Total Employees",  f"{total:,}",     f"{len(fdf):,} in current filter",   "c-blue",  ""),
        ("High Risk",        f"{hi:,}",         f"{hi/total*100:.1f}% of workforce","c-red",   ""),
        ("Medium Risk",      f"{med_r:,}",       f"{med_r/total*100:.1f}% watch-list","c-yellow",""),
        ("Actual Attrition", f"{att_rate:.1f}", "Historical rate in dataset",       "c-muted", "%"),
        ("Model AUC",        f"{best_auc}",      pipe["best_name"],                  "c-green", ""),
    ]):
        col.markdown(kpi(lbl,val,sub,color,sfx), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(sec("","Risk Distribution",""), unsafe_allow_html=True)
        rc = df["RiskCategory"].value_counts().reindex(["High","Medium","Low"]).reset_index()
        rc.columns = ["Risk","Count"]
        fig = go.Figure(go.Pie(
            labels=rc["Risk"],values=rc["Count"],hole=.62,
            marker=dict(colors=["#EF4444","#FFB547","#0FD47B"]),
            textinfo="label+percent",textfont=dict(family="DM Sans",size=13)))
        fig.update_layout(**LAYOUT, height=280,
            annotations=[dict(text=f"<b>{total:,}</b><br>employees",x=.5,y=.5,
                               showarrow=False,font=dict(size=14,color="#E2EAF4"))])
        st.plotly_chart(fig, width='stretch')

    with r2:
        st.markdown(sec("","Risk by Department",""), unsafe_allow_html=True)
        dr = df.groupby(["Department","RiskCategory"]).size().reset_index(name="n")
        fig = px.bar(dr,x="Department",y="n",color="RiskCategory",
                     color_discrete_map=RISK_COL,barmode="stack",template="plotly_dark")
        fig.update_layout(**LAYOUT, height=280,
                          legend=dict(orientation="h",y=1.12,font=dict(size=11)))
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, width='stretch')

    r3, r4 = st.columns([1.5,.5])
    with r3:
        st.markdown(sec("","Job Satisfaction vs Attrition Risk",""), unsafe_allow_html=True)
        samp = df.sample(min(600,len(df)),random_state=1)
        fig = px.scatter(samp,x="JobSatisfaction",y="AttritionProb",
                          color="RiskCategory",color_discrete_map=RISK_COL,
                          size="MonthlyIncome",opacity=.75,
                          hover_data=["EmployeeID","JobRole","Department"],
                          template="plotly_dark")
        fig.update_layout(**LAYOUT, height=280)
        st.plotly_chart(fig, width='stretch')

    with r4:
        st.markdown(sec("","Top Risk Drivers",""), unsafe_allow_html=True)
        total_imp = pipe["fi"]["Importance"].sum()
        for _,row in pipe["fi"].head(7).iterrows():
            pct = row["Importance"]/total_imp*100
            st.markdown(f"""<div style="margin-bottom:.6rem;">
              <div style="display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:.15rem;">
                <span style="color:#9AAFC4;">{row['Feature']}</span>
                <span style="font-family:'JetBrains Mono',monospace;font-weight:600;">{pct:.1f}%</span>
              </div>{pbar(pct*4.5)}</div>""", unsafe_allow_html=True)

    r5, r6 = st.columns(2)
    with r5:
        st.markdown(sec("","Overtime vs Attrition Rate",""), unsafe_allow_html=True)
        ot = df.groupby("OverTime")["Attrition"].mean().reset_index()
        ot["label"] = ot["OverTime"].map({0:"No Overtime",1:"Works Overtime"})
        fig = px.bar(ot,x="label",y="Attrition",color="label",
                     color_discrete_sequence=["#0FD47B","#EF4444"],
                     text=ot["Attrition"].apply(lambda x:f"{x*100:.1f}%"),template="plotly_dark")
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(**LAYOUT,height=250,showlegend=False,
                          yaxis_tickformat=".0%",yaxis_range=[0,.5])
        st.plotly_chart(fig, width='stretch')

    with r6:
        st.markdown(sec("","Monthly Income by Risk Category",""), unsafe_allow_html=True)
        fig = px.box(df,x="RiskCategory",y="MonthlyIncome",color="RiskCategory",
                     color_discrete_map=RISK_COL,
                     category_orders={"RiskCategory":["High","Medium","Low"]},
                     template="plotly_dark")
        fig.update_layout(**LAYOUT,height=250,showlegend=False)
        st.plotly_chart(fig, width='stretch')

    r7, r8 = st.columns(2)
    with r7:
        st.markdown(sec("","Attrition by Marital Status",""), unsafe_allow_html=True)
        ms = df.groupby("MaritalStatus")["Attrition"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(ms,x="MaritalStatus",y="Attrition",
                     color="Attrition",color_continuous_scale=["#0FD47B","#EF4444"],
                     text=ms["Attrition"].apply(lambda x:f"{x*100:.1f}%"),template="plotly_dark")
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(**LAYOUT,height=250,showlegend=False,
                          coloraxis_showscale=False,yaxis_tickformat=".0%",yaxis_range=[0,.4])
        st.plotly_chart(fig, width='stretch')

    with r8:
        st.markdown(sec("","Attrition by Business Travel",""), unsafe_allow_html=True)
        bt = df.groupby("BusinessTravel")["Attrition"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(bt,x="BusinessTravel",y="Attrition",
                     color="Attrition",color_continuous_scale=["#0FD47B","#FA4D1E"],
                     text=bt["Attrition"].apply(lambda x:f"{x*100:.1f}%"),template="plotly_dark")
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(**LAYOUT,height=250,showlegend=False,
                          coloraxis_showscale=False,yaxis_tickformat=".0%",yaxis_range=[0,.35])
        st.plotly_chart(fig, width='stretch')

# ═════════════════════════════════════════════════════════════
#  PAGE 2 — EMPLOYEE RISK PROFILES
# ═════════════════════════════════════════════════════════════
elif page == "🔍 Employee Risk Profiles":
    st.markdown(sec("🔍","Employee Risk Profiles","INDIVIDUAL"), unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["🗃️  Risk Table","👤  Individual Profile"])

    with tab1:
        fc1,fc2,fc3 = st.columns(3)
        with fc1: search = st.text_input("Search Employee ID","")
        with fc2:
            roles = ["All"] + sorted(df["JobRole"].dropna().unique().tolist())
            sel_role = st.selectbox("Job Role", roles)
        with fc3:
            sort_opt = st.selectbox("Sort by",["Risk Score ↓","Income ↑","Tenure ↑"])

        vdf = fdf.copy()
        if search:    vdf = vdf[vdf["EmployeeID"].str.contains(search,case=False)]
        if sel_role != "All": vdf = vdf[vdf["JobRole"]==sel_role]
        sort_map = {"Risk Score ↓":("AttritionProb",False),"Income ↑":("MonthlyIncome",True),"Tenure ↑":("YearsAtCompany",True)}
        sc_col,sc_asc = sort_map[sort_opt]
        vdf = vdf.sort_values(sc_col,ascending=sc_asc)

        st.markdown(f"**{len(vdf):,} employees** · Showing top 100")
        disp = vdf[["EmployeeID","Department","JobRole","MonthlyIncome","AttritionProb",
                     "RiskCategory","OverTime","JobSatisfaction","YearsAtCompany","MaritalStatus"]].head(100).copy()
        disp["AttritionProb"] = disp["AttritionProb"].apply(lambda x:f"{x*100:.1f}%")
        disp["OverTime"]      = disp["OverTime"].map({0:"No",1:"Yes"})
        disp["RiskCategory"]  = disp["RiskCategory"].astype(str)
        disp["MonthlyIncome"] = disp["MonthlyIncome"].apply(lambda x:f"${x:,}")

        styled = (disp.style
            .apply(lambda col:["background-color:#3D0E0E;color:#FCA5A5" if v=="High"
                                else "background-color:#3A2800;color:#FFB547" if v=="Medium"
                                else "background-color:#072420;color:#0FD47B" for v in col],
                   subset=["RiskCategory"])
            .map(lambda v:"color:#EF4444;font-weight:700" if v=="Yes" else "",
                      subset=["OverTime"]))
        st.dataframe(styled, use_container_width=True, height=440)

        hr = fdf[fdf["RiskCategory"]=="High"]
        s1,s2,s3,s4 = st.columns(4)
        for col,(lbl,val,sub,color,sfx) in zip([s1,s2,s3,s4],[
            ("High-Risk Count",  f"{len(hr):,}",                        "",                   "c-red",    ""),
            ("OT in High-Risk",  f"{hr['OverTime'].mean()*100:.0f}",    "of high-risk group", "c-orange", "%"),
            ("Avg Job Sat.",      f"{hr['JobSatisfaction'].mean():.2f}","/ 4.0",              "c-yellow", ""),
            ("Avg Tenure",        f"{hr['YearsAtCompany'].mean():.1f}", "years at company",   "c-blue",   ""),
        ]):
            col.markdown(kpi(lbl,val,sub,color,sfx), unsafe_allow_html=True)

    with tab2:
        emp_list = sorted(fdf["EmployeeID"].tolist())
        if not emp_list:
            st.info("No employees match current filters.")
        else:
            sel_emp = st.selectbox("Select Employee", emp_list)
            emp     = fdf[fdf["EmployeeID"]==sel_emp].iloc[0]
            r_val   = str(emp["RiskCategory"])
            r_color = {"High":"#EF4444","Medium":"#FFB547","Low":"#0FD47B"}.get(r_val,"#9AAFC4")

            ec1, ec2 = st.columns([1,1.5])
            with ec1:
                st.markdown(f"""
                <div style="background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:1.4rem;">
                  <div style="font-family:'Syne',sans-serif;font-size:1.05rem;font-weight:700;">{emp['EmployeeID']}</div>
                  <div style="font-size:.76rem;color:var(--muted);">{emp['JobRole']} · {emp['Department']}</div>
                  <div style="font-size:2.8rem;font-weight:800;color:{r_color};font-family:'Syne',sans-serif;margin:.7rem 0 .1rem;">{emp['AttritionProb']*100:.1f}%</div>
                  <div style="font-size:.73rem;color:var(--muted);margin-bottom:.4rem;">Predicted Attrition Probability</div>
                  {pbar(emp['AttritionProb']*100,r_color)}
                  <div style="margin-top:.7rem;">{rb(r_val)}</div>
                </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                for lbl,key,fmt in [
                    ("Age","Age",                          lambda v:f"{int(v)} years"),
                    ("Monthly Income","MonthlyIncome",     lambda v:f"${int(v):,}"),
                    ("Years at Company","YearsAtCompany",  lambda v:f"{int(v)} yrs"),
                    ("Overtime","OverTime",                 lambda v:"Yes 🔴" if v==1 else "No ✅"),
                    ("Job Level","JobLevel",                lambda v:f"Level {int(v)}"),
                    ("Education Field","EducationField",    str),
                    ("Marital Status","MaritalStatus",      str),
                    ("Business Travel","BusinessTravel",    str),
                    ("Yrs Since Promo","YearsSinceLastPromotion",lambda v:f"{int(v)} yrs"),
                    ("Stock Options","StockOptionLevel",    lambda v:f"Level {int(v)}"),
                ]:
                    if key in emp.index and pd.notna(emp[key]):
                        st.markdown(f'<div class="mini-stat"><span class="mini-label">{lbl}</span>'
                                    f'<span class="mini-val">{fmt(emp[key])}</span></div>',
                                    unsafe_allow_html=True)

            with ec2:
                cats = ["Job Satisfaction","Environment","Work-Life Balance","Job Involvement","Relationship Sat."]
                keys = ["JobSatisfaction","EnvironmentSatisfaction","WorkLifeBalance","JobInvolvement","RelationshipSatisfaction"]
                vals_ = [float(emp[k]) for k in keys]
                dept_avg = df[df["Department"]==emp["Department"]][keys].mean().tolist()

                fig_r = go.Figure()
                fig_r.add_trace(go.Scatterpolar(
                    r=vals_+[vals_[0]],theta=cats+[cats[0]],
                    fill="toself",fillcolor=hex_rgba("#FA4D1E",.18),
                    line=dict(color="#FA4D1E",width=2),name=emp["EmployeeID"]))
                fig_r.add_trace(go.Scatterpolar(
                    r=dept_avg+[dept_avg[0]],theta=cats+[cats[0]],
                    fill="toself",fillcolor=hex_rgba("#3B9EFF",.10),
                    line=dict(color="#3B9EFF",width=1.5,dash="dash"),name=f"{emp['Department']} avg"))
                fig_r.update_layout(
                    polar=dict(radialaxis=dict(visible=True,range=[0,4],color="#5A7394"),bgcolor="rgba(0,0,0,0)"),
                    paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color="#E2EAF4"),
                    legend=dict(orientation="h",y=-.12),
                    margin=dict(t=20,b=30,l=20,r=20),height=320)
                st.plotly_chart(fig_r, width='stretch')

                st.markdown('<div style="font-size:.88rem;font-weight:700;margin:.4rem 0 .5rem;">⚠️ Identified Risk Drivers</div>',unsafe_allow_html=True)
                drivers=[]
                if emp["OverTime"]==1:              drivers.append(("Works overtime — 2.9× higher attrition risk","#EF4444"))
                if emp["JobSatisfaction"]<=2:       drivers.append((f"Low job satisfaction ({int(emp['JobSatisfaction'])}/4)","#EF4444"))
                if emp["EnvironmentSatisfaction"]<=2:drivers.append((f"Poor environment satisfaction ({int(emp['EnvironmentSatisfaction'])}/4)","#FFB547"))
                if emp["YearsSinceLastPromotion"]>=3:drivers.append((f"No promotion in {int(emp['YearsSinceLastPromotion'])} years","#FFB547"))
                if emp["WorkLifeBalance"]<=2:       drivers.append((f"Poor work-life balance ({int(emp['WorkLifeBalance'])}/4)","#FFB547"))
                if emp["StockOptionLevel"]==0:      drivers.append(("No stock options granted","#3B9EFF"))
                if emp["DistanceFromHome"]>20:      drivers.append((f"Long commute — {int(emp['DistanceFromHome'])} km","#3B9EFF"))
                if emp["MaritalStatus"]=="Single":  drivers.append(("Single — lower organizational embeddedness","#3B9EFF"))
                if not drivers:                     drivers.append(("No critical risk flags detected ✅","#0FD47B"))
                for txt,c in drivers[:6]:
                    st.markdown(f'<div class="driver"><div class="driver-dot" style="background:{c};"></div>{txt}</div>',unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════
#  PAGE 3 — DEPARTMENT ANALYTICS
# ═════════════════════════════════════════════════════════════
elif page == "🏢 Department Analytics":
    st.markdown(sec("🏢","Department Analytics","AGGREGATED"), unsafe_allow_html=True)

    sel = st.selectbox("Select Department", sorted(df["Department"].unique().tolist()))
    ddf = df[df["Department"]==sel]

    k1,k2,k3,k4 = st.columns(4)
    for col,(lbl,val,sub,color,sfx) in zip([k1,k2,k3,k4],[
        ("Headcount",      f"{len(ddf):,}",                                  sel,             "c-blue",  ""),
        ("High-Risk %",    f"{(ddf['RiskCategory']=='High').mean()*100:.1f}","of department", "c-red",   "%"),
        ("Avg Risk Score", f"{ddf['AttritionProb'].mean()*100:.1f}",         "predicted",     "c-orange","%"),
        ("Avg Income",     f"${ddf['MonthlyIncome'].mean():,.0f}",            "monthly",       "c-green", ""),
    ]):
        col.markdown(kpi(lbl,val,sub,color,sfx), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    da1, da2 = st.columns(2)
    with da1:
        st.markdown(sec("","Avg Risk Score by Job Role",""), unsafe_allow_html=True)
        rr = ddf.groupby("JobRole")["AttritionProb"].mean().sort_values().reset_index()
        fig = px.bar(rr,x="AttritionProb",y="JobRole",orientation="h",
                     color="AttritionProb",color_continuous_scale=["#0FD47B","#FFB547","#EF4444"],
                     text=rr["AttritionProb"].apply(lambda x:f"{x*100:.1f}%"),template="plotly_dark")
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(**LAYOUT,height=320,coloraxis_showscale=False,
                          xaxis_tickformat=".0%",xaxis_range=[0,rr["AttritionProb"].max()*1.25])
        st.plotly_chart(fig, width='stretch')

    with da2:
        st.markdown(sec("","Satisfaction Heatmap by Role",""), unsafe_allow_html=True)
        sat_cols=["JobSatisfaction","EnvironmentSatisfaction","WorkLifeBalance","JobInvolvement"]
        hm = ddf.groupby("JobRole")[sat_cols].mean().round(2)
        fig = px.imshow(hm,color_continuous_scale=["#EF4444","#FFB547","#0FD47B"],
                        aspect="auto",template="plotly_dark",zmin=1,zmax=4,text_auto=True)
        fig.update_layout(**LAYOUT,height=320)
        st.plotly_chart(fig, width='stretch')

    db1, db2 = st.columns(2)
    with db1:
        st.markdown(sec("","Attrition Probability Distribution",""), unsafe_allow_html=True)
        fig = px.histogram(ddf,x="AttritionProb",nbins=25,color="RiskCategory",
                           color_discrete_map=RISK_COL,barmode="overlay",opacity=.8,template="plotly_dark")
        fig.update_layout(**LAYOUT,height=260,legend=dict(orientation="h",y=1.1,font=dict(size=11)))
        st.plotly_chart(fig, width='stretch')

    with db2:
        st.markdown(sec("","Years at Company vs Risk Score",""), unsafe_allow_html=True)
        fig = px.scatter(ddf,x="YearsAtCompany",y="AttritionProb",
                         color="RiskCategory",color_discrete_map=RISK_COL,
                         opacity=.75,template="plotly_dark",
                         hover_data=["EmployeeID","JobRole"])
        fig.update_layout(**LAYOUT,height=260)
        st.plotly_chart(fig, width='stretch')

    st.markdown(sec("","Role-Level Risk Summary",""), unsafe_allow_html=True)
    summary = (ddf.groupby("JobRole").agg(
        Headcount      =("EmployeeID","count"),
        High_Risk      =("RiskCategory",lambda x:(x=="High").sum()),
        Avg_Risk_Score =("AttritionProb",lambda x:f"{x.mean()*100:.1f}%"),
        Avg_Income     =("MonthlyIncome", lambda x:f"${x.mean():,.0f}"),
        OT_Rate        =("OverTime",       lambda x:f"{x.mean()*100:.0f}%"),
        Avg_Job_Sat    =("JobSatisfaction",lambda x:f"{x.mean():.2f}"),
    ).reset_index())
    summary.columns=["Job Role","Headcount","High Risk","Avg Risk %","Avg Income","OT Rate","Avg Job Sat."]
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════
#  PAGE 4 — MODEL INTELLIGENCE
# ═════════════════════════════════════════════════════════════
elif page == "🤖 Model Intelligence":
    st.markdown(sec("🤖","Model Intelligence","ML ENGINE"), unsafe_allow_html=True)
    tab_cmp, tab_fi, tab_cm = st.tabs(["📈 Model Comparison","🔬 Feature Importance","🧩 Confusion Matrix"])

    with tab_cmp:
        metrics_list=["AUC","Accuracy","Precision","Recall","F1"]
        fig_r=go.Figure()
        clrs=["#FA4D1E","#3B9EFF","#0FD47B"]
        for (name,vals),c in zip(pipe["results"].items(),clrs):
            v=[vals[m] for m in metrics_list]
            fig_r.add_trace(go.Scatterpolar(r=v+[v[0]],theta=metrics_list+[metrics_list[0]],
                fill="toself",fillcolor=hex_rgba(c,.13),line=dict(color=c,width=2),name=name))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(range=[0,1],color="#5A7394"),bgcolor="rgba(0,0,0,0)"),
            paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color="#E2EAF4"),
            legend=dict(orientation="h",y=-.12,font=dict(size=12)),
            height=380,margin=dict(t=20,b=40,l=20,r=20))
        st.plotly_chart(fig_r, width='stretch')

        mdf=pd.DataFrame([{"Model":k,**{m:v for m,v in vals.items() if m!="CM"}} for k,vals in pipe["results"].items()])
        st.dataframe(mdf.style.highlight_max(subset=metrics_list, color="#0A2A10"),use_container_width=True, hide_index=True)
        bst=pipe["results"][pipe["best_name"]]
        st.markdown(f"""<div class="banner">✅ <strong>{pipe['best_name']}</strong> selected as production model — AUC <strong>{bst['AUC']}</strong> · Recall <strong>{bst['Recall']}</strong> · F1 <strong>{bst['F1']}</strong></div>""",unsafe_allow_html=True)

    with tab_fi:
        st.markdown(sec("","Feature Importance — Top 12 Predictors",""), unsafe_allow_html=True)
        fi_s=pipe["fi"].sort_values("Importance")
        fig=px.bar(fi_s,x="Importance",y="Feature",orientation="h",
                   color="Importance",color_continuous_scale=["#1E2D42","#FFB547","#FA4D1E"],
                   text=fi_s["Importance"].apply(lambda x:f"{x:.3f}"),template="plotly_dark")
        fig.update_traces(textposition="outside",marker_line_width=0)
        fig.update_layout(**LAYOUT, height=440, coloraxis_showscale=False,
                          xaxis_range=[0, fi_s["Importance"].max()*1.18])
        fig.update_yaxes(autorange=True, gridcolor="#1E2D42")
        st.plotly_chart(fig, width='stretch')

        st.markdown(sec("","Driver Interpretation Guide",""), unsafe_allow_html=True)
        interps={
            "OverTime":               ("🔴 Highest impact — overtime employees are ~2.9× more likely to leave","#EF4444"),
            "MonthlyIncome":          ("🟠 Higher income strongly lowers flight risk — review compression bands","#FF6B35"),
            "JobSatisfaction":        ("🟠 Low satisfaction (1–2) is a strong leading indicator of departure","#FF6B35"),
            "TotalWorkingYears":      ("🟡 Experienced employees are more stable — tenure builds embeddedness","#FFB547"),
            "YearsAtCompany":         ("🟡 U-shaped pattern — new hires and long-stagnant employees are riskiest","#FFB547"),
            "EnvironmentSatisfaction":("🟡 Poor environment is a persistent push factor across all departments","#FFB547"),
            "Age":                    ("🔵 Younger employees (<30) show higher mobility and attrition rates","#3B9EFF"),
        }
        for feat,(desc,color) in interps.items():
            if feat in pipe["fi"]["Feature"].values:
                st.markdown(f'<div class="driver"><div class="driver-dot" style="background:{color};"></div>'
                            f'<strong>{feat}:</strong>&nbsp;{desc}</div>',unsafe_allow_html=True)

    with tab_cm:
        cm_model=st.selectbox("Select Model",list(pipe["results"].keys()))
        cm=pipe["results"][cm_model]["CM"]
        labels=["Stayed","Left"]
        fig=px.imshow(cm,x=labels,y=labels,text_auto=True,
                      color_continuous_scale=["#080C14","#FA4D1E"],template="plotly_dark")
        fig.update_layout(**LAYOUT,height=340,xaxis_title="Predicted",yaxis_title="Actual")
        st.plotly_chart(fig, width='stretch')

        tp=cm[1][1]; fp=cm[0][1]; fn=cm[1][0]; tn_=cm[0][0]
        prec_=tp/(tp+fp) if (tp+fp)>0 else 0
        rec_ =tp/(tp+fn) if (tp+fn)>0 else 0
        q1,q2,q3,q4=st.columns(4)
        for col,(lbl,val,sub,color) in zip([q1,q2,q3,q4],[
            ("True Positives",  tp,  "Correctly flagged at-risk",  "c-red"),
            ("True Negatives",  tn_, "Correctly cleared as stable","c-green"),
            ("False Positives", fp,  "Unnecessary HR alerts",      "c-yellow"),
            ("False Negatives", fn,  "Missed — left undetected",   "c-muted"),
        ]):
            col.markdown(kpi(lbl,val,sub,color), unsafe_allow_html=True)
        st.markdown(f"""<div class="banner" style="margin-top:1rem;">The model identifies <strong>{tp}</strong> of <strong>{tp+fn}</strong> actual departures (<strong>{rec_*100:.1f}%</strong> recall). Precision: <strong>{prec_*100:.1f}%</strong> of flagged employees genuinely left.</div>""",unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════
#  PAGE 5 — WHAT-IF SIMULATOR
# ═════════════════════════════════════════════════════════════
elif page == "🔮 What-If Simulator":
    st.markdown(sec("🔮","What-If Scenario Simulator","INTERACTIVE"), unsafe_allow_html=True)
    st.markdown("""<div class="banner">Adjust any attribute and watch the predicted risk update in real time. Use this to simulate the impact of HR interventions before committing resources.</div>""",unsafe_allow_html=True)

    wc1, wc2 = st.columns([1,1.2])
    def med(col): return int(df[col].median())

    with wc1:
        st.markdown("**Profile Controls**")
        w_age    = st.slider("Age",                       18, 60, med("Age"))
        w_jsat   = st.slider("Job Satisfaction",           1,  4, med("JobSatisfaction"))
        w_esat   = st.slider("Environment Satisfaction",   1,  4, med("EnvironmentSatisfaction"))
        w_wlb    = st.slider("Work-Life Balance",          1,  4, med("WorkLifeBalance"))
        w_jinv   = st.slider("Job Involvement",            1,  4, med("JobInvolvement"))
        w_rsat   = st.slider("Relationship Satisfaction",  1,  4, med("RelationshipSatisfaction"))
        w_ot     = st.radio("Overtime",["No","Yes"],horizontal=True)
        w_dist   = st.slider("Distance from Home (km)",    1, 29, med("DistanceFromHome"))
        w_yrs    = st.slider("Years at Company",           0, 40, med("YearsAtCompany"))
        w_promo  = st.slider("Years Since Last Promotion", 0, 15, med("YearsSinceLastPromotion"))
        w_income = st.slider("Monthly Income ($)",       1009,19999, med("MonthlyIncome"),step=250)
        w_stock  = st.slider("Stock Option Level",          0,  3, med("StockOptionLevel"))
        w_nco    = st.slider("Num Companies Worked",        0,  9, med("NumCompaniesWorked"))
        w_jlevel = st.slider("Job Level",                   1,  5, med("JobLevel"))
        w_totyr  = st.slider("Total Working Years",         0, 40, med("TotalWorkingYears"))
        w_hike   = st.slider("Percent Salary Hike",        11, 25, med("PercentSalaryHike"))
        w_train  = st.slider("Trainings Last Year",         0,  6, med("TrainingTimesLastYear"))
        w_travel = st.selectbox("Business Travel",["Travel_Rarely","Travel_Frequently","Non-Travel"])
        w_marital= st.selectbox("Marital Status",["Single","Married","Divorced"])
        w_dept   = st.selectbox("Department",["Research & Development","Sales","Human Resources"])

    with wc2:
        travel_enc  = {"Non-Travel":1,"Travel_Frequently":0,"Travel_Rarely":2}
        marital_enc = {"Divorced":0,"Married":1,"Single":2}
        dept_enc    = {"Human Resources":0,"Research & Development":1,"Sales":2}

        feat_vals = {
            "Age":w_age,"OverTime":1 if w_ot=="Yes" else 0,
            "EnvironmentSatisfaction":w_esat,"JobSatisfaction":w_jsat,
            "WorkLifeBalance":w_wlb,"JobInvolvement":w_jinv,
            "RelationshipSatisfaction":w_rsat,"DistanceFromHome":w_dist,
            "NumCompaniesWorked":w_nco,"StockOptionLevel":w_stock,
            "MonthlyIncome":w_income,"JobLevel":w_jlevel,
            "YearsAtCompany":w_yrs,"YearsInCurrentRole":min(w_yrs,med("YearsInCurrentRole")),
            "YearsSinceLastPromotion":w_promo,"TotalWorkingYears":w_totyr,
            "TrainingTimesLastYear":w_train,"PercentSalaryHike":w_hike,
            "HourlyRate":med("HourlyRate"),"DailyRate":med("DailyRate"),
            "Department_enc":dept_enc.get(w_dept,1),
            "BusinessTravel_enc":travel_enc.get(w_travel,2),
            "MaritalStatus_enc":marital_enc.get(w_marital,1),
            "Gender_enc":0,"JobRole_enc":1,"EducationField_enc":0,
        }
        X_in   = np.array([[feat_vals.get(f,0) for f in pipe["feat_cols"]]])
        prob_w = float(pipe["best_model"].predict_proba(pipe["scaler"].transform(X_in))[0][1])
        risk_w = "High" if prob_w>risk_thresh else "Medium" if prob_w>.30 else "Low"
        rc_w   = {"High":"#EF4444","Medium":"#FFB547","Low":"#0FD47B"}[risk_w]

        fig_g=go.Figure(go.Indicator(
            mode="gauge+number",value=round(prob_w*100,1),
            number={"suffix":"%","font":{"size":58,"family":"Syne","color":rc_w}},
            gauge={
                "axis":{"range":[0,100],"tickcolor":"#5A7394","tickwidth":1},
                "bar":{"color":rc_w,"thickness":.28},"bgcolor":"#0F1623","borderwidth":0,
                "steps":[{"range":[0,30],"color":"#061A14"},{"range":[30,60],"color":"#1A1400"},{"range":[60,100],"color":"#1A0608"}],
                "threshold":{"line":{"color":"#E2EAF4","width":3},"thickness":.82,"value":risk_thresh*100},
            },
            title={"text":"Predicted Attrition Probability","font":{"size":13,"color":"#5A7394"}},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color="#E2EAF4"),
                            height=295,margin=dict(t=40,b=10,l=30,r=30))
        st.plotly_chart(fig_g, width='stretch')

        st.markdown(f'<div style="text-align:center;margin:-1rem 0 1.3rem;">{rb(risk_w)}</div>',unsafe_allow_html=True)

        st.markdown("**💡 Recommended HR Interventions**")
        ivs=[]
        if w_ot=="Yes":       ivs.append(("Reduce Overtime",             "Flex hours / extra headcount","#EF4444"))
        if w_jsat<=2:         ivs.append(("Address Job Satisfaction",    "Role redesign, mentoring program","#EF4444"))
        if w_esat<=2:         ivs.append(("Improve Work Environment",    "Culture audit, workspace ergonomics","#FFB547"))
        if w_promo>=3:        ivs.append(("Career Progression Review",   "Formal promotion conversation within 30 days","#FFB547"))
        if w_wlb<=2:          ivs.append(("Work-Life Balance Initiative","Flexible work policy, wellness program","#FFB547"))
        if w_stock==0:        ivs.append(("Grant Stock Options",         "Equity stake improves long-term retention","#3B9EFF"))
        if w_dist>20:         ivs.append(("Offer Hybrid / Remote Work",  f"{w_dist} km commute is a persistent stressor","#3B9EFF"))
        if w_marital=="Single":ivs.append(("Social & Community Programs","Single employees benefit from team-building","#3B9EFF"))
        if not ivs:           ivs.append(("Profile Is Stable ✅",        "Continue standard engagement programmes","#0FD47B"))
        for action,desc,color in ivs[:5]:
            st.markdown(f"""<div style="background:var(--card);border:1px solid var(--border);border-left:3px solid {color};border-radius:9px;padding:.7rem 1rem;margin:.3rem 0;">
              <div style="font-size:.83rem;font-weight:600;">{action}</div>
              <div style="font-size:.73rem;color:var(--muted);margin-top:.1rem;">{desc}</div></div>""",unsafe_allow_html=True)

        st.markdown("<br>**📊 Intervention Scenario Comparison**")
        base=prob_w*100
        sc_df=pd.DataFrame({
            "Scenario":["Current Profile","Remove Overtime" if w_ot=="Yes" else "No OT Change",
                         "Boost Job Sat." if w_jsat<=2 else "Sat. Already OK",
                         "Promotion Given" if w_promo>=3 else "Promo Recent","All Interventions"],
            "Risk %":[base,
                       max(base-18,1) if w_ot=="Yes" else base,
                       max(base-14,1) if w_jsat<=2 else base,
                       max(base-10,1) if w_promo>=3 else base,
                       max(base-35,1)],
        })
        fig_sc=px.bar(sc_df,x="Scenario",y="Risk %",
                      color="Risk %",color_continuous_scale=["#0FD47B","#FFB547","#EF4444"],
                      text=sc_df["Risk %"].apply(lambda x:f"{x:.1f}%"),template="plotly_dark")
        fig_sc.update_traces(textposition="outside",marker_line_width=0)
        fig_sc.update_layout(**LAYOUT,height=230,coloraxis_showscale=False,
                              yaxis_range=[0,105],xaxis_tickangle=-10)
        st.plotly_chart(fig_sc, width='stretch')
