"""
Rasd - Early Warning System & Dynamic Competitor Intelligence for Mobile Apps
Live search -> scrape -> feature engineering -> model benchmark -> dashboard -> triage -> Gemini report
"""
import os
import re
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google_play_scraper import Sort, app as google_play_app, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from report_export import PDFReportError, build_executive_pdf

# ----------------------------------------------------------------------------
# Page + theme
# ----------------------------------------------------------------------------
st.set_page_config(page_title="رصد (Rasd) | تحليل التطبيقات والمنافسين", page_icon="📡", layout="wide")

ACCENT = "#0F9D7A"
COMP_COLORS = ["#7562C7", "#D96B4D", "#397DB8", "#C28A19"]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Noto Sans Arabic', 'Inter', sans-serif; }
.stApp, .hero, .hero p, .hero h1, .hero-meta, .step, .step h4, .step p,
.stMarkdown, .stCaption, .stTabs, div[data-testid="stMetric"] {
        font-family: 'Noto Sans Arabic', 'Inter', sans-serif !important; }
:root { color-scheme: light; }
.stApp { direction: rtl; text-align: right; background: #f4f7fb; color: #233247; }
div[data-testid="stAppViewContainer"] { direction: rtl; }
.block-container { max-width: 1420px; padding-top: 2rem; padding-bottom: 3rem; }
section[data-testid="stSidebar"] { background: #ffffff; border-left: 1px solid #e1e8f0; }
section[data-testid="stSidebar"] > div { padding: 1.2rem .9rem 2rem; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #64748b; }
section[data-testid="stSidebar"] h4 {
        padding-right: .65rem; border-right: 3px solid #0f9d7a; margin-top: 1.5rem; color: #08785e; }
.sidebar-brand { display: grid; justify-items: center; gap: .3rem; padding: 1rem .5rem 1.3rem;
        margin: 0 0 1.2rem; border-bottom: 1px solid #e1e8f0; text-align: center; }
.sidebar-logo { display: grid; place-items: center; width: 54px; height: 54px; margin-bottom: .35rem;
        border-radius: 18px; color: #08785e; background: #e4f5ef; font-size: 1.7rem;
        box-shadow: 0 8px 18px rgba(15,157,122,.12); }
.sidebar-brand strong { color: #172b45; font-size: 1.2rem; letter-spacing: .2px; }
.sidebar-brand small { color: #64748b; font-size: .78rem; }
.stApp, .stApp p, .stApp label, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stWidgetLabel"] { color: #334155; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #172b45; }
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {
        direction: rtl !important; text-align: right !important; }
.st-key-executive-report {
        direction: rtl; text-align: right; background: #ffffff; border: 1px solid #dce7ed;
        border-radius: 18px; padding: 1.2rem 1.5rem; box-shadow: 0 8px 22px rgba(31,55,80,.05); }
.st-key-executive-report [data-testid="stMarkdownContainer"] {
        direction: rtl !important; text-align: right !important; unicode-bidi: plaintext;
        line-height: 1.9; overflow-wrap: anywhere; }
.st-key-executive-report [data-testid="stMarkdownContainer"] h1,
.st-key-executive-report [data-testid="stMarkdownContainer"] h2,
.st-key-executive-report [data-testid="stMarkdownContainer"] h3 {
        direction: rtl; text-align: right; unicode-bidi: plaintext; line-height: 1.55; }
.st-key-executive-report [data-testid="stMarkdownContainer"] h2 {
        margin-top: 1.6rem; padding-bottom: .45rem; border-bottom: 1px solid #e6edf2; }
.st-key-executive-report [data-testid="stMarkdownContainer"] p {
        margin: .55rem 0 1rem; text-align: right; unicode-bidi: plaintext; }
.st-key-executive-report [data-testid="stMarkdownContainer"] ol,
.st-key-executive-report [data-testid="stMarkdownContainer"] ul {
        direction: rtl; text-align: right; padding-inline-start: 1.6rem; padding-inline-end: 0;
        margin: .5rem 0 1rem; }
.st-key-executive-report [data-testid="stMarkdownContainer"] li {
        padding-inline-start: .2rem; margin: .35rem 0; line-height: 1.85;
        text-align: right; unicode-bidi: plaintext; }
.st-key-executive-report [data-testid="stMarkdownContainer"] table {
        display: block; width: 100%; overflow-x: auto; border-collapse: collapse;
        direction: rtl; text-align: right; white-space: normal; }
.st-key-executive-report [data-testid="stMarkdownContainer"] th,
.st-key-executive-report [data-testid="stMarkdownContainer"] td {
        min-width: 7rem; max-width: 24rem; padding: .7rem .8rem; vertical-align: top;
        text-align: right; line-height: 1.75; overflow-wrap: anywhere; unicode-bidi: plaintext;
        border-bottom: 1px solid #e6edf2; }
.st-key-executive-report [data-testid="stMarkdownContainer"] th {
        background: #eef5fa; color: #172b45; font-weight: 700; }
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h3 {
        direction: rtl !important; text-align: right !important; }
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] ol,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] ul {
        direction: rtl !important; padding-inline-start: 1.8rem; padding-inline-end: 0; }
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div { text-align: right; }
.stApp [data-testid="stAlert"] { direction: rtl; text-align: right; }
.stApp [data-testid="stExpander"], .stApp [data-testid="stForm"] {
        background: #ffffff; border: 1px solid #e0e8f0; border-radius: 16px; }
.stApp [data-testid="stExpander"] details summary { direction: rtl; }
.stApp [data-testid="stMetric"] { text-align: right; }
.stApp [data-testid="stMetricValue"] { font-size: 1.55rem; }
.stApp [data-testid="stMarkdownContainer"] h2 { margin-top: 1.6rem; margin-bottom: .35rem; }
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stMarkdownContainer"] h4 { margin-top: 1.2rem; margin-bottom: .45rem; }
.hero { position: relative; overflow: hidden; padding: 34px 38px; border-radius: 26px; margin: 4px 0 24px;
        background: linear-gradient(115deg, #ffffff, #eef5fa 58%, #e8f5f1);
        border: 1px solid #dce7ed; box-shadow: 0 14px 36px rgba(31,55,80,.08); }
.hero:after { content: ""; position: absolute; width: 230px; height: 230px; border-radius: 50%;
        left: -60px; top: -110px; background: rgba(15,157,122,.09); filter: blur(2px); }
.hero-kicker { display: inline-block; padding: 5px 12px; margin-bottom: 13px; border-radius: 999px;
        color: #08785e; background: #e4f5ef; border: 1px solid #c5e9dd;
        font-size: .82rem; font-weight: 700; }
.hero h1 { position: relative; z-index: 1; margin: 0; font-size: clamp(1.7rem, 3vw, 2.45rem);
        font-weight: 800; letter-spacing: -.5px; color: #172b45; }
.hero h1 span { color: #0f9d7a; }
.hero p { position: relative; z-index: 1; max-width: 850px; margin: 10px 0 0; color: #52657b; font-size: 1rem; line-height: 1.9; }
.hero-meta { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 19px; }
.hero-meta span { padding: 6px 11px; border: 1px solid #dce7ed; border-radius: 999px;
        background: rgba(255,255,255,.8); color: #52657b; font-size: .78rem; }
.app-logo-card { display: flex; align-items: center; gap: 11px; min-width: 0; min-height: 82px;
        padding: 12px 14px; background: #ffffff; border: 1px solid #e0e8f0; border-radius: 16px;
        box-shadow: 0 7px 18px rgba(31,55,80,.05); direction: rtl; text-align: right; }
.app-logo-card.primary { border-right: 4px solid #0f9d7a; }
.app-logo-card.compact { min-height: 64px; margin: 7px 0; padding: 9px 11px; box-shadow: none; }
.app-logo-card img, .app-logo-placeholder { flex: 0 0 48px; width: 48px; height: 48px;
        object-fit: contain; padding: 3px; border: 1px solid #e6edf2; border-radius: 13px;
        background: #ffffff; }
.app-logo-placeholder { display: grid; place-items: center; background: #e4f5ef;
        color: #0f9d7a; font-size: 1.45rem; }
.app-logo-copy { min-width: 0; display: grid; gap: 4px; }
.app-logo-copy strong { color: #24364b; font-size: .9rem; line-height: 1.45; overflow-wrap: anywhere; }
.app-logo-copy small { color: #64748b; font-size: .75rem; }
.step { background: #ffffff; border: 1px solid #e0e8f0;
        border-radius: 18px; padding: 20px; min-height: 145px; box-shadow: 0 8px 22px rgba(31,55,80,.06); }
.step b { display: inline-grid; place-items: center; width: 34px; height: 34px; border-radius: 11px;
        color: #ffffff; background: #0f9d7a; font-size: 1rem; }
.step h4 { margin: 12px 0 5px; color: #172b45; font-size: 1rem; }
.step p { color: #5e7085; margin: 0; font-size: .88rem; line-height: 1.7; }
div[data-testid="stMetric"] { height: 100%; background: #ffffff;
        border: 1px solid #e0e8f0; padding: 19px 20px; border-radius: 18px;
        box-shadow: 0 8px 22px rgba(31,55,80,.06); }
div[data-testid="stMetricLabel"] { color: #5e7085; }
div[data-testid="stMetricValue"] { font-weight: 800; color: #172b45; }
div[data-testid="stMetricDelta"] { font-size: .8rem; }
.banner { padding: 16px 20px; border-radius: 16px; margin: 14px 0 22px; font-weight: 500; line-height: 1.8; }
.banner.good { background: #eaf7f1; border: 1px solid #b9e4d3; color: #17684f; }
.banner.bad { background: #fff0ef; border: 1px solid #f1c7c3; color: #9b3933; }
.summary-box { padding: 17px 21px; margin: 0 0 18px; border: 1px solid #dce9e5;
        border-right: 4px solid #0f9d7a; border-radius: 17px; background: #ffffff;
        box-shadow: 0 7px 20px rgba(31,55,80,.05); line-height: 1.9;
        direction: rtl; text-align: right; unicode-bidi: plaintext; }
.summary-box p { margin: 5px 0; color: #334155; direction: rtl; text-align: right; unicode-bidi: plaintext; }
.summary-box .summary-footnote { margin-top: 12px; padding-top: 10px; border-top: 1px solid #edf1f5;
        color: #64748b; font-size: .88rem; }
.tab-summary { margin-top: 24px; padding: 18px 22px; }
.tab-summary > strong { display: block; margin-bottom: 8px; color: #08785e; font-size: 1.05rem; }
.tab-summary ul { margin: 0; padding-inline-start: 1.4rem; padding-inline-end: 0; line-height: 1.9; }
.tab-summary li { margin: .35rem 0; color: #334155; }
.risk { padding: 20px 22px; border-radius: 18px; font-size: 1rem; line-height: 1.9; }
.risk.low { background: #eaf7f1; border: 1px solid #b9e4d3; color: #17684f; }
.risk.med { background: #fff7e5; border: 1px solid #efd99e; color: #795b0b; }
.risk.high { background: #fff0ef; border: 1px solid #f1c7c3; color: #9b3933; }
button[kind="primary"] { background: #0f9d7a !important; color:#ffffff !important;
        font-weight: 800 !important; border: 0 !important; box-shadow: 0 6px 16px rgba(15,157,122,.18); }
.stApp button[kind="primary"], .stApp button[kind="primary"] * {
        color: #ffffff !important; }
.stApp button[kind="secondary"], .stApp button[kind="tertiary"],
.stApp div[data-testid="stDownloadButton"] button {
        background: #edf3f8 !important; color: #1e293b !important;
        border: 1px solid #cbd8e4 !important; font-weight: 650 !important; }
.stApp button[kind="secondary"] *, .stApp button[kind="tertiary"] *,
.stApp div[data-testid="stDownloadButton"] button * { color: #1e293b !important; }
.stApp button { direction: rtl; }
.stApp button[kind="primary"]:hover { background: #08785e !important; transform: translateY(-1px); }
.stApp button[kind="secondary"]:hover, .stApp button[kind="tertiary"]:hover,
.stApp div[data-testid="stDownloadButton"] button:hover { background: #dce8f1 !important; }
.stApp button:disabled { opacity: .62; cursor: not-allowed; }
.tab-intro { margin: 0 0 18px; padding: 15px 19px; border: 1px solid #d5e4ef;
        border-right: 4px solid #397db8; border-radius: 16px; background: #eef5fa;
        color: #24364b; line-height: 1.9; direction: rtl; text-align: right; }
.tab-intro strong { display: block; margin-bottom: 4px; color: #1b4e73; font-size: 1rem; }
.tab-intro p { margin: 0; color: #334155 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 7px; border-bottom: 1px solid #dce5ee; direction: rtl; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { min-height: 46px; padding: 0 14px; font-weight: 650; color: #5e7085;
        background: #ffffff; border: 1px solid #e0e8f0; border-radius: 12px 12px 0 0; }
.stTabs [aria-selected="true"] { color: #08785e !important; background: #eaf7f1; }
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border: 1px solid #e0e8f0; border-radius: 15px; overflow: hidden; }
div[data-testid="stPlotlyChart"] { padding: 8px; border: 1px solid #e0e8f0; border-radius: 18px;
        background: #ffffff; box-shadow: 0 6px 18px rgba(31,55,80,.04); }
.stApp [data-testid="stForm"], .stApp [data-testid="stExpander"] {
        border: 1px solid #e0e8f0; border-radius: 18px; box-shadow: 0 8px 20px rgba(31,55,80,.04); }
@media (max-width: 700px) {
    .block-container { padding: 1rem .8rem 2rem; }
    .hero { padding: 25px 20px; border-radius: 20px; }
    .hero h1 { font-size: 1.65rem; }
    .stTabs [data-baseweb="tab"] { padding: 0 9px; font-size: .82rem; }
    .summary-box { padding: 13px 15px; }
    .st-key-executive-kpis [data-testid="stMetric"] { padding: 14px 12px; border-radius: 15px; }
    .st-key-executive-kpis [data-testid="stMetricValue"] { font-size: 1.25rem !important; }
    .sidebar-brand { padding-top: .5rem; }
    div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: calc(50% - .4rem) !important; flex: 1 1 calc(50% - .4rem);
    }
}
footer, #MainMenu { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEMO_APPS = {
    "Uber Eats": "com.ubercab.eats",
    "DoorDash": "com.dd.doordash",
    "Grubhub": "com.grubhub.android",
    "Deliveroo": "com.deliveroo.orderapp",
    "Just Eat": "com.justeat.app.uk",
}
COUNTRIES = {
    "السعودية": ("sa", "ar"),
    "الإمارات": ("ae", "ar"),
    "مصر": ("eg", "ar"),
    "الأردن": ("jo", "ar"),
    "فلسطين": ("ps", "ar"),
    "الولايات المتحدة": ("us", "en"),
    "المملكة المتحدة": ("gb", "en"),
    "كندا": ("ca", "en"),
    "أستراليا": ("au", "en"),
    "ألمانيا": ("de", "en"),
    "فرنسا": ("fr", "en"),
}

CRASH_RX = r"crash|freez|froze|bug|glitch|error|broken|not working|doesn'?t work|won'?t (open|load|work)|stuck|fail|force clos|تعطل|تعطّل|انهيار|تجمّد|تجمد|خلل|خطأ|لا يعمل|لا تفتح|عالق|فشل"
ISSUES = {
    "Crashes & bugs": CRASH_RX,
    "Login & account": r"log ?in|sign ?in|password|account|verif|banned|locked|suspend|تسجيل الدخول|كلمة المرور|الحساب|تحقق|محظور|مقفل",
    "Payments & refunds": r"refund|charge|payment|credit card|money|price|fee|overcharg|promo|coupon|استرداد|استرجاع|دفع|بطاقة|رسوم|السعر|مبلغ|خصم|قسيمة",
    "Delivery & orders": r"deliver|driver|late|cold|missing|wrong order|cancel|never arrived|courier|توصيل|مندوب|متأخر|بارد|ناقص|طلب خاطئ|إلغاء|لم يصل",
    "Slow performance": r"slow|lag|loading|spinning|takes forever|hang|بطيء|بطء|تحميل|يستغرق|يعلق|تعليق",
}
FEATURES = ["text_len", "word_count", "exclam_count", "thumbs_up", "crash_kw_count", "caps_ratio", "hour"]
FEATURE_LABELS = {
    "text_len": "طول المراجعة", "word_count": "عدد الكلمات", "exclam_count": "علامات التعجب",
    "thumbs_up": "الإعجابات", "crash_kw_count": "كلمات الأعطال الحرجة",
    "caps_ratio": "نسبة الأحرف الكبيرة", "hour": "ساعة النشر",
}
ISSUE_LABELS_AR = {
    "Crashes & bugs": "الأعطال والأخطاء",
    "Login & account": "تسجيل الدخول والحساب",
    "Payments & refunds": "المدفوعات والاسترداد",
    "Delivery & orders": "التوصيل والطلبات",
    "Slow performance": "بطء الأداء",
}
TREND_COLUMN_LABELS_AR = {
    "App": "التطبيق",
    "Previous 7 days (reviews)": "مراجعات الأيام السبعة السابقة",
    "Previous critical (%)": "الشكاوى الحرجة سابقًا (%)",
    "Latest 7 days (reviews)": "مراجعات آخر 7 أيام",
    "Latest critical (%)": "الشكاوى الحرجة حاليًا (%)",
    "Change (percentage points)": "التغير (نقطة مئوية)",
    "Status": "الحالة",
}
MODEL_LABELS_AR = {
    "Logistic Regression": "الانحدار اللوجستي (Logistic Regression)",
    "Random Forest": "الغابة العشوائية (Random Forest)",
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "") or st.session_state.get("manual_key", "")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_reviews(app_id, n, lang, country):
    data, _ = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=n)
    df = pd.DataFrame(data)
    if df.empty:
        return df
    return df[["reviewId", "content", "score", "thumbsUpCount", "at"]]


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_app_icon(app_id, lang, country):
    details = google_play_app(app_id, lang=lang, country=country)
    return details.get("icon")


def clean_text(t):
    t = re.sub(r"http\S+", " ", str(t))
    return re.sub(r"\s+", " ", t).strip()


def normalize_for_matching(text):
    text = str(text).lower()
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return text.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ة": "ه",
    }))


def matches_issue(text, pattern):
    return bool(re.search(normalize_for_matching(pattern), normalize_for_matching(text)))


def text_features(text, thumbs=0, hour=12):
    t = clean_text(text)
    letters = [c for c in t if c.isalpha()]
    return {
        "text_len": len(t),
        "word_count": len(t.split()),
        "exclam_count": sum(t.count(mark) for mark in ("!", "！", "‼")),
        "thumbs_up": thumbs,
        "crash_kw_count": len(re.findall(normalize_for_matching(CRASH_RX), normalize_for_matching(t))),
        "caps_ratio": (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        "hour": hour,
    }


def build_dataset(frames):
    df = pd.concat(frames, ignore_index=True).drop_duplicates("reviewId")
    df = df.dropna(subset=["content", "score"])
    df["content"] = df["content"].map(clean_text)
    df = df[df["content"].str.len() > 0].copy()
    df["clean"] = df["content"].str.lower()
    df["at"] = pd.to_datetime(df["at"])
    feats = pd.DataFrame(
        [text_features(t, th, h) for t, th, h in zip(df["content"], df["thumbsUpCount"], df["at"].dt.hour)],
        index=df.index,
    )
    df = pd.concat([df, feats], axis=1)
    df["critical"] = (df["score"] <= 2).astype(int)
    return df.rename(columns={"thumbsUpCount": "likes"}).reset_index(drop=True)


def train_models(df):
    y = df["critical"]
    if y.nunique() < 2 or y.value_counts().min() < 5:
        return None
    X = df[FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    rows, cms = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yte, p),
            "Precision": precision_score(yte, p, zero_division=0),
            "Recall": recall_score(yte, p, zero_division=0),
        })
        cms[name] = confusion_matrix(yte, p, labels=[0, 1])
    table = pd.DataFrame(rows)
    best = table.sort_values(["Recall", "Precision"], ascending=False).iloc[0]["Model"]
    return {"models": models, "table": table, "cms": cms, "best": best, "n_test": len(yte)}


def feature_importance(res):
    m = res["models"][res["best"]]
    if hasattr(m, "feature_importances_"):
        imp = m.feature_importances_
    else:
        imp = np.abs(m[-1].coef_[0])
        imp = imp / imp.sum()
    return pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in FEATURES], "Importance": imp}).sort_values("Importance")


def app_summary(df):
    return (
        df.groupby("app_name")
        .agg(reviews=("score", "size"), avg_rating=("score", "mean"),
             critical_reviews=("critical", "sum"),
             critical_pct=("critical", lambda x: 100 * x.mean()), avg_likes=("likes", "mean"))
        .reset_index()
    )


def issue_table(df):
    crit = df[df["critical"] == 1]
    rows = []
    for app in df["app_name"].drop_duplicates():
        group = crit[crit["app_name"] == app]
        for issue, rx in ISSUES.items():
            share = 100 * group["content"].map(lambda text: matches_issue(text, rx)).mean() if not group.empty else 0.0
            rows.append({"app_name": app, "Issue": issue, "Share of critical reviews (%)": share})
    return pd.DataFrame(rows)


def complaint_trends(df, min_reviews=5, alert_threshold=10):
    weekly = (
        df.assign(week=df["at"].dt.strftime("%G-W%V"))
        .groupby(["week", "app_name"])
        .agg(
            reviews=("critical", "size"),
            critical_pct=("critical", lambda values: 100 * values.mean()),
        )
        .reset_index()
        .sort_values("week")
    )

    latest = df["at"].max()
    recent_start = latest - pd.Timedelta(days=7)
    previous_start = recent_start - pd.Timedelta(days=7)
    rows = []
    for app, group in df.groupby("app_name"):
        recent = group[(group["at"] > recent_start) & (group["at"] <= latest)]
        previous = group[(group["at"] > previous_start) & (group["at"] <= recent_start)]
        recent_pct = 100 * recent["critical"].mean() if not recent.empty else np.nan
        previous_pct = 100 * previous["critical"].mean() if not previous.empty else np.nan
        enough_data = len(recent) >= min_reviews and len(previous) >= min_reviews
        change = recent_pct - previous_pct if enough_data else np.nan
        if not enough_data:
            status = f"Insufficient data (need {min_reviews}+ reviews per period)"
        elif change >= alert_threshold:
            status = "Alert: complaints rising"
        elif change > 0:
            status = "Slight increase"
        else:
            status = "Stable or decreasing"
        rows.append({
            "App": app,
            "Previous 7 days (reviews)": len(previous),
            "Previous critical (%)": previous_pct,
            "Latest 7 days (reviews)": len(recent),
            "Latest critical (%)": recent_pct,
            "Change (percentage points)": change,
            "Status": status,
        })
    return weekly, pd.DataFrame(rows)


def style(fig, h=380):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=h, margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Noto Sans Arabic, Inter", color="#334155"),
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="#e7edf3", zerolinecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#e7edf3", zerolinecolor="#cbd5e1")
    return fig


def render_user_guide():
    with st.expander("📘 دليل الاستخدام وشرح النتائج — افتحي هذا القسم عند الحاجة", expanded=False):
        st.markdown(
            """
### ما وظيفة هذا المشروع؟
تجمع منصة رصد (Rasd) أحدث مراجعات التطبيقات من **Google Play** للبلد الذي تختارينه، ثم تلخص تقييمات المستخدمين وتقارن تطبيقك بمنافسيه. كما تدرّب نموذجين آليين لتمييز المراجعات الحرجة، وتعرض مؤشرات تساعدك على تحديد ما يستحق المتابعة. النتائج مؤشرات مساعدة وليست حكمًا نهائيًا أو بديلًا عن قراءة المراجعات الأصلية.

### ابدئي التحليل خطوة بخطوة
1. من **الشريط الجانبي** اختاري بلد متجر Google Play. اختيار السعودية أو الإمارات أو مصر أو الأردن أو فلسطين يطلب المراجعات بالعربية؛ البلدان الأخرى تستخدم الإنجليزية.
2. اختاري **تطبيقنا** من القائمة. لإضافة تطبيق غير موجود، اكتبي اسمه في خانة البحث واضغطي **بحث**، ثم اختاريه من قائمة التطبيقات بعد إضافته.
3. اختاري من 2 إلى 4 منافسين، وحددي عدد المراجعات المطلوب جلبها **لكل تطبيق**. العدد الأكبر قد يستغرق وقتًا أطول، وقد لا تتوفر مراجعات كافية لبعض التطبيقات أو البلدان.
4. اضغطي **ابدأ التحليل** وانتظري اكتمال جلب المراجعات وتجهيز المقارنة. إذا ظهرت رسالة تعذر الجلب، راجعي اسم التطبيق والبلد أو جرّبي تطبيقًا آخر.
5. اقرئي **الخلاصة التنفيذية** الظاهرة أعلى الصفحة أولًا، ثم افتحي القسم المتخصص من التبويبات عند الحاجة إلى التفاصيل أو تنزيل البيانات.

### أين أجد كل نتيجة؟
- **تحليل السوق:** جدول مقارنة التطبيقات والرسوم الخاصة بالتقييمات، ونسب الشكاوى، وفئات المشكلات وتوزيع النجوم.
- **النماذج:** مقاييس النموذجين ومصفوفة الالتباس والعوامل التي أثرت في تصنيف النموذج الأفضل.
- **فحص مراجعة:** الصقي مراجعة جديدة واضغطي زر التحليل لرؤية احتمال كونها حرجة، مستوى الخطورة، وإجراءات متابعة مقترحة.
- **التقرير:** أنشئي تقريرًا عربيًا باستخدام Gemini أو ملخصًا محليًا، ثم نزّلي التقرير منسقًا بصيغة PDF أو TXT والبيانات المنظفة بصيغة CSV.
- **البيانات:** راجعي المراجعات التي جُمعت وحقولها، أو نزّليها بصيغة CSV. نص المراجعة يبقى بلغته الأصلية ولا تتم ترجمته تلقائيًا.
- **الاتجاهات:** تابعي تغير نسبة الشكاوى عبر الأسابيع، وجدول مقارنة آخر 7 أيام بالـ7 أيام السابقة.

### كيف أقرأ الأرقام؟
- يعتبر التحليل المراجعة **حرجة إذا كان تقييمها نجمة أو نجمتين**؛ والتقييمات من 3 إلى 5 نجوم غير حرجة وفق هذا التعريف.
- **نسبة الشكاوى الحرجة** هي عدد المراجعات الحرجة مقسومًا على مراجعات التطبيق التي جُمعت. قارنيها بمتوسط المنافسين، لا بعدد الشكاوى وحده.
- **الدقة (Accuracy):** نسبة كل التوقعات الصحيحة من جميع المراجعات المختبرة. **الإحكام (Precision):** من المراجعات التي صنفها النموذج حرجة، كم واحدة كانت حرجة فعلًا. **الاستدعاء (Recall):** من الشكاوى الحرجة الفعلية، كم واحدة اكتشفها النموذج.
- يختار التطبيق النموذج صاحب أعلى **استدعاء** (ثم الإحكام عند التعادل)، لتقليل احتمال تفويت شكوى حرجة. الاختبار يستخدم جزءًا منفصلًا من البيانات، لذلك قد تختلف النتيجة على مراجعات جديدة.
- **مصفوفة الالتباس:** الصفوف تمثل التصنيف الفعلي والأعمدة التصنيف المتوقع؛ الخانة التي تجمع «حرجة» فعليًا و«حرجة» متوقعة هي الشكاوى التي اكتشفها النموذج.
- في فحص المراجعة، الاحتمال أقل من 35% منخفض، ومن 35% إلى أقل من 65% متوسط، و65% فأكثر مرتفع. هذا تقدير آلي وليس تأكيدًا بأن المراجعة صحيحة أو أن المشكلة حدثت.
- **تنبيهات الاتجاهات:** تقارن الأيام السبعة الأخيرة بحسب تاريخ أحدث مراجعة مع الأيام السبعة السابقة لها. يلزم 5 مراجعات على الأقل في كل فترة؛ والزيادة بمقدار 10 نقاط مئوية أو أكثر تُظهر تنبيهًا. قلة البيانات تعني «لا يمكن الحكم»، وليس أن الأداء مستقر.
- تصنيف أسباب الشكاوى يعتمد على كلمات مفتاحية، وقد تتداخل الفئات أو لا تلتقط صياغة غير متوقعة. افتحي تبويب **البيانات** واقرئي النصوص الأصلية للتحقق من أي استنتاج مهم.

### تنبيه عن العينة
المقارنة مبنية على عدد المراجعات الذي طلبتِه والمتاح من Google Play وقت تشغيل التحليل، وليست بالضرورة كل مراجعات التطبيق. اختلاف البلد واللغة وحداثة المراجعات يؤثر في النتائج؛ استخدمي المؤشرات لتحديد ما يستحق التحقيق، ثم تحققي من المراجعات والسياق قبل اتخاذ قرار.
"""
        )


def render_tab_intro(text):
    st.markdown(
        f'<div class="tab-intro"><strong>ℹ️ ملخص هذا التبويب</strong><p>{escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


def render_tab_summary(items, footnote):
    list_items = "".join(f"<li>{escape(item)}</li>" for item in items)
    st.markdown(
        f'<div class="summary-box tab-summary"><strong>🔎 الخلاصة والاستنتاج</strong>'
        f'<ul>{list_items}</ul><p class="summary-footnote">{escape(footnote)}</p></div>',
        unsafe_allow_html=True,
    )


def color_map(primary, apps):
    cm, i = {primary: ACCENT}, 0
    for a in apps:
        if a != primary:
            cm[a] = COMP_COLORS[i % len(COMP_COLORS)]
            i += 1
    return cm


def app_logo_card(name, icon, is_primary=False, compact=False):
    image = (
        f'<img src="{escape(icon, quote=True)}" alt="شعار {escape(name, quote=True)}">'
        if icon
        else '<span class="app-logo-placeholder" aria-hidden="true">📱</span>'
    )
    classes = "app-logo-card"
    if is_primary:
        classes += " primary"
    if compact:
        classes += " compact"
    role = "التطبيق الرئيسي" if is_primary else "منافس"
    return (
        f'<div class="{classes}" dir="rtl">{image}'
        f'<span class="app-logo-copy"><strong>{escape(name)}</strong><small>{role}</small></span></div>'
    )


def risk_level(p):
    if p >= 0.65:
        return "high", "🔴 خطورة مرتفعة", "صعّدي الحالة إلى مسؤول الفريق التقني، وردّي علنًا خلال 24 ساعة."
    if p >= 0.35:
        return "med", "🟠 خطورة متوسطة", "حوّلي الحالة إلى فريق الدعم وحددي مالك الميزة لمتابعتها."
    return "low", "🟢 خطورة منخفضة", "لا حاجة للتصعيد حاليًا؛ راقبي ظهور شكاوى مشابهة."


def recommendations(text):
    recs = [
        f"• تم رصد **{ISSUE_LABELS_AR[k]}**: أحِيليها للفريق المسؤول وراجعي آخر تحديث."
        for k, rx in ISSUES.items() if matches_issue(text, rx)
    ]
    return recs or ["• لم يُحدَّد نوع شكوى بعينه؛ راجعي المراجعة يدويًا وقدّمي اعتذارًا ورابط الدعم."]


def offline_report(df, summ, issues, primary):
    comps = summ[summ.app_name != primary]
    me = summ[summ.app_name == primary].iloc[0]
    lines = [f"التقرير التنفيذي (ملخص محلي) - {primary}", f"تاريخ الإنشاء: {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines.append(f"{primary}: متوسط التقييم {me.avg_rating:.2f} من 5، ونسبة الشكاوى الحرجة {me.critical_pct:.1f}% من {int(me.reviews)} مراجعة.")
    lines.append(f"متوسط الشكاوى الحرجة لدى المنافسين: {comps.critical_pct.mean():.1f}%.\n")
    for app, g in issues.groupby("app_name"):
        if g["Share of critical reviews (%)"].max() == 0:
            lines.append(f"- {app}: لم تُرصد شكاوى حرجة ضمن العينة.")
            continue
        top = g.sort_values("Share of critical reviews (%)", ascending=False).iloc[0]
        lines.append(f"- {app}: أبرز فئة شكاوى هي {ISSUE_LABELS_AR.get(top['Issue'], top['Issue'])} ({top['Share of critical reviews (%)']:.0f}% من الشكاوى الحرجة)")
    lines.append("\nأضيفي مفتاح Gemini API لإنشاء تقرير استراتيجي موسّع بالذكاء الاصطناعي.")
    return "\n".join(lines)


def cleaned_reviews_table(df):
    cleaned = df[[
        "app_name", "score", "critical", "likes", "text_len", "word_count",
        "exclam_count", "crash_kw_count", "caps_ratio", "hour", "at", "content",
    ]].rename(columns={
        "app_name": "التطبيق",
        "score": "التقييم (نجوم)",
        "critical": "شكوى حرجة",
        "likes": "الإعجابات",
        "text_len": "طول النص",
        "word_count": "عدد الكلمات",
        "exclam_count": "علامات التعجب",
        "crash_kw_count": "كلمات الأعطال",
        "caps_ratio": "نسبة الأحرف الكبيرة",
        "hour": "ساعة النشر",
        "at": "تاريخ المراجعة",
        "content": "نص المراجعة (باللغة الأصلية)",
    })
    cleaned["شكوى حرجة"] = cleaned["شكوى حرجة"].map({0: "لا", 1: "نعم"})
    return cleaned


def gemini_report(df, summ, issues, primary, key):
    from google import genai

    summary_ar = summ.rename(columns={
        "app_name": "التطبيق",
        "reviews": "عدد المراجعات",
        "avg_rating": "متوسط التقييم",
        "critical_pct": "الشكاوى الحرجة (%)",
        "avg_likes": "متوسط الإعجابات",
    })
    issues_ar = issues.assign(Issue=issues["Issue"].map(ISSUE_LABELS_AR)).rename(columns={
        "app_name": "التطبيق",
        "Issue": "فئة الشكوى",
        "Share of critical reviews (%)": "النسبة من الشكاوى الحرجة (%)",
    })
    ctx = [summary_ar.round(2).to_string(index=False), "\nنسب فئات الشكاوى الحرجة (%):", issues_ar.round(1).to_string(index=False)]
    for app, g in df[df.critical == 1].groupby("app_name"):
        top = g.sort_values("likes", ascending=False).head(3)
        ctx.append(f"\nأكثر المراجعات الحرجة إعجابًا لتطبيق {app} (النص الأصلي):")
        ctx += [f"- ({r.score} نجوم، {r.likes} إعجابًا) {r.content[:220]}" for r in top.itertuples()]
    prompt = f"""أنت محلل أول لاستخبارات المنتجات. التطبيق الرئيسي هو "{primary}".
اكتب تقريرًا تنفيذيًا عربيًا واضحًا اعتمادًا على البيانات أدناه فقط. استخدم Markdown صالحًا، من دون HTML أو كتل شيفرة، والتزم بهذا الترتيب والعناوين:
## 1. الملخص التنفيذي
ثلاث نقاط موجزة، كل نقطة فكرة واحدة.
## 2. أبرز نقاط الضعف لدى المنافسين
عنوان فرعي لكل منافس، وتحته فقرة قصيرة أو نقاط مدعومة بمراجعات العينة.
## 3. موقع التطبيق الرئيسي مقارنة بالمنافسين
لخّص نقاط القوة والضعف، وميّز بوضوح بين ما تدعمه البيانات وما لا يمكن استنتاجه.
## 4. أولويات التطوير
جدول Markdown من خمسة صفوف مرتبة، بأعمدة: الترتيب، الأولوية، الإجراء المقترح، الأثر المتوقع، الجهد (صغير/متوسط/كبير).
## 5. خطة العمل خلال 30 يومًا
جدول Markdown بأعمدة: الفترة، الأعمال، النتيجة أو مؤشر النجاح. قسّم الخطة إلى أربعة أسابيع.
اكتب بالفصحى، واجعل الفقرات قصيرة ومترابطة، واستخدم صياغة متسقة. لا تكرر العناوين أو الترقيم، ولا تضع أكثر من فكرة في الفقرة. لا تخترع أسبابًا أو نتائج غير موجودة؛ اذكر صراحةً عندما لا تكفي العينة للاستنتاج. أبقِ أسماء التطبيقات والمصطلحات الأجنبية كما هي، مع صياغة عربية حولها.

البيانات:
{chr(10).join(ctx)}"""
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
    last_err = None
    for model in ("gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"):
        try:
            return client.models.generate_content(model=model, contents=prompt).text
        except Exception as e:  # busy / unavailable -> try the next model
            last_err = e
    raise last_err


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
st.session_state.setdefault("catalog", dict(DEMO_APPS))
st.session_state.setdefault("hits", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("report", None)
st.session_state.setdefault("app_icons", {})
st.session_state.setdefault("app_icon_errors", {})

# ----------------------------------------------------------------------------
# Sidebar - search & selection (Requirement 1)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-logo">📡</span>'
        '<strong>رصد</strong><small>Rasd · ذكاء المنتجات وتحليل المنافسين</small></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### 1 · السوق")
    country_name = st.selectbox("بلد متجر Google Play", list(COUNTRIES), index=0)
    country, lang = COUNTRIES[country_name]
    st.caption("اختيار السعودية أو الإمارات أو مصر أو الأردن أو فلسطين يجلب المراجعات باللغة العربية عند توفرها.")

    st.markdown("#### 2 · البحث في Google Play")
    q = st.text_input("اسم التطبيق", placeholder="مثال: Zomato أو Glovo أو Careem")
    if st.button("🔎 بحث", use_container_width=True) and q.strip():
        try:
            hits = search(q.strip(), lang=lang, country=country, n_hits=8)
            st.session_state.hits = hits
            for h in hits:
                st.session_state.catalog.setdefault(h["title"], h["appId"])
                if h.get("icon"):
                    st.session_state.app_icons[h["title"]] = h["icon"]
                    st.session_state.app_icon_errors.pop(h["title"], None)
        except Exception as e:
            st.error(f"تعذّر البحث: {e}")
    if st.session_state.hits:
        st.caption("التطبيقات المطابقة التي أضيفت للقائمة: " + " · ".join(h["title"] for h in st.session_state.hits[:6]))

    st.markdown("#### 3 · اختيار التطبيقات")
    names = list(st.session_state.catalog)
    primary = st.selectbox("تطبيقنا", names, index=names.index("Uber Eats") if "Uber Eats" in names else 0)
    opts = [n for n in names if n != primary]
    default = [d for d in ["DoorDash", "Grubhub", "Deliveroo"] if d in opts]
    comps = st.multiselect("المنافسون (2–4)", opts, default=default, max_selections=4)
    n_rev = st.slider("عدد المراجعات لكل تطبيق", 200, 3000, 600, 100)
    go_btn = st.button("🚀 ابدأ التحليل", type="primary", use_container_width=True, disabled=len(comps) < 2)
    if len(comps) < 2:
        st.warning("اختاري منافسَين على الأقل.")

    selected_apps = [primary] + comps
    for app_name in selected_apps:
        if app_name not in st.session_state.app_icons and app_name not in st.session_state.app_icon_errors:
            try:
                icon = fetch_app_icon(st.session_state.catalog[app_name], lang, country)
            except Exception as e:
                st.session_state.app_icon_errors[app_name] = str(e)
            else:
                if icon:
                    st.session_state.app_icons[app_name] = icon
                else:
                    st.session_state.app_icon_errors[app_name] = "لم يتوفر رابط شعار للتطبيق."

    st.markdown("#### التطبيقات المختارة")
    for app_name in selected_apps:
        st.markdown(
            app_logo_card(
                app_name,
                st.session_state.app_icons.get(app_name),
                is_primary=app_name == primary,
                compact=True,
            ),
            unsafe_allow_html=True,
        )
    unavailable_icons = [name for name in selected_apps if name in st.session_state.app_icon_errors]
    if unavailable_icons:
        st.warning(
            "تعذّر تحميل شعار بعض التطبيقات من Google Play؛ تظهر أيقونة بديلة: "
            + "، ".join(unavailable_icons)
        )

    st.markdown("---")
    if not get_api_key():
        st.text_input("مفتاح Gemini API (اختياري)", type="password", key="manual_key")

# ----------------------------------------------------------------------------
# Pipeline (Requirements 2 & 3)
# ----------------------------------------------------------------------------
if go_btn:
    frames, warns = [], []
    bar = st.progress(0.0, text="جارٍ البدء…")
    all_apps = [primary] + comps
    for i, name in enumerate(all_apps):
        bar.progress(i / len(all_apps), text=f"جارٍ جلب المراجعات: {name}")
        try:
            d = fetch_reviews(st.session_state.catalog[name], n_rev, lang, country)
        except Exception as e:
            warns.append(f"{name}: تعذّر جلب المراجعات ({e})")
            continue
        if d.empty:
            warns.append(f"{name}: لم تُعثر على مراجعات في هذا المتجر أو البلد؛ تم التخطي.")
            continue
        d = d.copy()
        d["app_name"] = name
        frames.append(d)
    bar.progress(0.9, text="جارٍ تجهيز الميزات وتدريب النماذج…")
    if primary not in [f["app_name"].iloc[0] for f in frames] or len(frames) < 2:
        bar.empty()
        st.session_state.result = None
        st.error("البيانات غير كافية: نحتاج مراجعات لتطبيقنا ولمنافس واحد على الأقل. جرّبي تطبيقات أو بلدًا آخر.")
        for w in warns:
            st.warning(w)
    else:
        df = build_dataset(frames)
        res = train_models(df)
        st.session_state.result = {"df": df, "res": res, "primary": primary, "warns": warns, "country": country_name}
        st.session_state.report = None
        bar.empty()

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
st.markdown(
    """<div class="hero"><span class="hero-kicker">منصة ذكاء المنتجات · Google Play</span>
<h1><span>رصد</span> | رؤية أوضح لصوت المستخدم</h1>
<p>حلّلي مراجعات التطبيقات، قارني أداء المنافسين، واكتشفي مؤشرات الشكاوى قبل أن تتحول إلى مشكلة أكبر.</p>
<div class="hero-meta"><span>تحليل المراجعات</span><span>مقارنة المنافسين</span><span>تنبيهات مبكرة</span><span>تقارير تنفيذية</span></div></div>""",
    unsafe_allow_html=True,
)

R = st.session_state.result
if not R:
    st.markdown("## ابدئي من هنا")
    c = st.columns(4)
    steps = [("1", "اختيار البلد", "حددي سوق Google Play الذي تريدين تحليل مراجعاته."),
             ("2", "اختيار التطبيقات", "اختاري تطبيقك ومنافسَين على الأقل للمقارنة."),
             ("3", "بدء التحليل", "اضغطي الزر في الشريط الجانبي وانتظري جمع البيانات."),
             ("4", "قراءة النتائج", "ابدئي بالخلاصة ثم افتحي التبويب المناسب للتفاصيل.")]
    for col, (n, t, d) in zip(c, steps):
        col.markdown(f'<div class="step"><b>{n}</b><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    st.info("👈 ابدئي بإعداد التطبيق والمنافسين من الشريط الجانبي. الدليل أدناه يشرح كل خطوة ومكان ظهور نتائجها.")
    render_user_guide()
    st.stop()

df, res, primary = R["df"], R["res"], R["primary"]
for w in R["warns"]:
    st.warning(w)
apps = df["app_name"].unique().tolist()
cmap = color_map(primary, apps)
summ = app_summary(df)
issues = issue_table(df)
weekly, comparisons = complaint_trends(df)

primary_summary = summ[summ.app_name == primary].iloc[0]
competitor_avg = float(summ[summ.app_name != primary].critical_pct.mean())
critical_gap = float(primary_summary.critical_pct - competitor_avg)
critical_difference = abs(critical_gap)
if critical_gap < 0:
    comparison_text = f"نسبة الشكاوى الحرجة في {escape(primary)} أقل من متوسط المنافسين بمقدار {critical_difference:.1f} نقطة مئوية."
elif critical_gap > 0:
    comparison_text = f"نسبة الشكاوى الحرجة في {escape(primary)} أعلى من متوسط المنافسين بمقدار {critical_difference:.1f} نقطة مئوية؛ راجعي الشكاوى الأكثر تكرارًا."
else:
    comparison_text = f"نسبة الشكاوى الحرجة في {escape(primary)} تساوي متوسط المنافسين تقريبًا."
if critical_gap < 0:
    report_comparison_text = (
        f"نسبة الشكاوى الحرجة في {primary} أقل من متوسط المنافسين بمقدار {critical_difference:.1f} نقطة مئوية."
    )
elif critical_gap > 0:
    report_comparison_text = (
        f"نسبة الشكاوى الحرجة في {primary} أعلى من متوسط المنافسين بمقدار {critical_difference:.1f} نقطة مئوية."
    )
else:
    report_comparison_text = f"نسبة الشكاوى الحرجة في {primary} تساوي متوسط المنافسين تقريبًا."

primary_issues = issues[issues.app_name == primary].sort_values("Share of critical reviews (%)", ascending=False)
top_issue = primary_issues.iloc[0]
if int(primary_summary.critical_reviews) == 0 or float(top_issue["Share of critical reviews (%)"]) == 0:
    issue_text = "لم تظهر مراجعات حرجة كافية لتحديد فئة شكوى بارزة."
else:
    issue_text = (
        f"أكثر الفئات المطابقة للكلمات المفتاحية لدى {escape(primary)} هي "
        f"{escape(ISSUE_LABELS_AR.get(top_issue['Issue'], top_issue['Issue']))} "
        f"({top_issue['Share of critical reviews (%)']:.1f}% من الشكاوى الحرجة)."
    )
if int(primary_summary.critical_reviews) == 0 or float(top_issue["Share of critical reviews (%)"]) == 0:
    report_issue_text = "لم تظهر مراجعات حرجة كافية لتحديد فئة شكوى بارزة."
else:
    report_issue_text = (
        f"أكثر الفئات المطابقة للكلمات المفتاحية لدى {primary} هي "
        f"{ISSUE_LABELS_AR.get(top_issue['Issue'], top_issue['Issue'])} "
        f"({top_issue['Share of critical reviews (%)']:.1f}% من الشكاوى الحرجة)."
    )

alerts = comparisons[comparisons["Status"] == "Alert: complaints rising"]
insufficient_trend_data = comparisons["Status"].str.startswith("Insufficient").any()
if not alerts.empty:
    alert_names = "، ".join(escape(name) for name in alerts["App"].tolist())
    trend_summary = f"تنبيه اتجاهات للتطبيقات: {alert_names}. راجعي تبويب الاتجاهات للتفاصيل."
elif insufficient_trend_data:
    trend_summary = "بيانات آخر أسبوعين غير كافية لإصدار حكم على اتجاه الشكاوى."
else:
    trend_summary = "لم يظهر ارتفاع يبلغ حد التنبيه في الفترات التي أمكن مقارنتها."

st.markdown("## الخلاصة التنفيذية")
st.caption(
    f"قراءة سريعة لنتيجة {escape(primary)} في {escape(R.get('country', 'البلد المحدد'))} "
    f"مقابل {len(summ) - 1} منافسين، اعتمادًا على {int(summ.reviews.sum()):,} مراجعة جُمعت."
)
with st.container(key="executive-kpis"):
    summary_metrics = st.columns(4)
    summary_metrics[0].metric("متوسط تقييم تطبيقك", f"{primary_summary.avg_rating:.2f} / 5")
    summary_metrics[1].metric("الشكاوى الحرجة", f"{primary_summary.critical_pct:.1f}%", f"{int(primary_summary.critical_reviews):,} مراجعة")
    summary_metrics[2].metric("متوسط المنافسين", f"{competitor_avg:.1f}%")
    summary_metrics[3].metric(
        "الفارق عن المنافسين",
        f"{critical_difference:.1f} نقطة",
        "أقل" if critical_gap < 0 else ("أعلى" if critical_gap > 0 else "مماثل"),
        delta_color="inverse" if critical_gap > 0 else "normal",
    )

if res is None:
    model_summary = "لم تتوفر فئتا مراجعات كافيتان لتدريب نموذج موثوق؛ يمكنك متابعة مقارنة السوق والبيانات."
else:
    selected_model = res["table"].loc[res["table"]["Model"] == res["best"]].iloc[0]
    model_summary = (
        f"النموذج المختار: {MODEL_LABELS_AR[res['best']]} "
        f"(استدعاء {selected_model['Recall']:.1%} على بيانات الاختبار)."
    )
st.markdown(
    f'<div class="summary-box">'
    f'<p><b>مقارنة المنافسين:</b> {comparison_text}</p>'
    f'<p><b>أبرز فئة شكاوى:</b> {issue_text}</p>'
    f'<p><b>النموذج والاتجاهات:</b> {escape(model_summary)} {trend_summary}</p>'
    f'<p class="summary-footnote">تُحسب الشكوى الحرجة من تقييم نجمة أو نجمتين. هذه خلاصة للعينة المتاحة وليست حكمًا نهائيًا؛ افتحي دليل الاستخدام أدناه لفهم الحدود والتفاصيل.</p>'
    f'</div>',
    unsafe_allow_html=True,
)
render_user_guide()

t1, t2, t3, t4, t5, t6 = st.tabs([
    "📊 تحليل السوق", "🤖 النماذج", "🚨 فحص مراجعة",
    "🧠 التقرير", "🗂 البيانات", "📈 الاتجاهات",
])

# ---- Dashboard (Requirement 4) --------------------------------------------
with t1:
    render_tab_intro(
        "يعرض الجدول عدد المراجعات ومتوسط النجوم ونسبة الشكاوى لكل تطبيق. الشكوى الحرجة تقييمها نجمة أو نجمتان؛ "
        "قارني النسب لا الأعداد فقط لأن أحجام العينات قد تختلف. الرسوم توضح التقييمات، وفئات الشكاوى المطابقة لكلمات مفتاحية، وتوزيع النجوم."
    )
    st.markdown("#### التطبيقات قيد المقارنة")
    logo_columns = st.columns(len(apps))
    for column, app_name in zip(logo_columns, apps):
        column.markdown(
            app_logo_card(
                app_name,
                st.session_state.app_icons.get(app_name),
                is_primary=app_name == primary,
            ),
            unsafe_allow_html=True,
        )
    st.markdown("### تفاصيل السوق")
    st.caption("تفاصيل المقارنة بين التطبيق الرئيسي والمنافسين المختارين.")
    st.markdown("#### جدول مقارنة التطبيقات")
    comparison = summ.rename(columns={
        "app_name": "التطبيق",
        "reviews": "عدد المراجعات",
        "avg_rating": "متوسط التقييم",
        "critical_reviews": "المراجعات الحرجة",
        "critical_pct": "الشكاوى الحرجة (%)",
        "avg_likes": "متوسط الإعجابات",
    }).copy()
    comparison.insert(1, "الدور", ["التطبيق الرئيسي" if name == primary else "منافس" for name in summ["app_name"]])
    st.dataframe(
        comparison.style.format({
            "عدد المراجعات": "{:,.0f}",
            "متوسط التقييم": "{:.2f} / 5",
            "المراجعات الحرجة": "{:,.0f}",
            "الشكاوى الحرجة (%)": "{:.1f}%",
            "متوسط الإعجابات": "{:.1f}",
        }).highlight_max(subset=["متوسط التقييم"], color="#dff3ea")
          .highlight_min(subset=["الشكاوى الحرجة (%)"], color="#dff3ea"),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("#### نظرة بصرية على السوق")
    a, b = st.columns(2)
    f1 = px.bar(summ, x="app_name", y="avg_rating", color="app_name", color_discrete_map=cmap, text=summ.avg_rating.round(2), title="متوسط التقييم")
    f1.update_yaxes(range=[0, 5], title="التقييم من 5"); f1.update_layout(showlegend=False, xaxis_title="")
    a.plotly_chart(style(f1), use_container_width=True)
    f2 = px.bar(summ, x="app_name", y="critical_pct", color="app_name", color_discrete_map=cmap, text=summ.critical_pct.round(1), title="نسبة الشكاوى الحرجة (≤ نجمتين)")
    f2.update_layout(showlegend=False, xaxis_title="", yaxis_title="النسبة المئوية")
    b.plotly_chart(style(f2), use_container_width=True)
    c, d = st.columns(2)
    chart_issues = issues.assign(Issue=issues["Issue"].map(ISSUE_LABELS_AR))
    f3 = px.bar(chart_issues, x="Issue", y="Share of critical reviews (%)", color="app_name", barmode="group", color_discrete_map=cmap, title="أبرز أسباب الشكاوى")
    f3.update_layout(xaxis_title="فئة الشكوى", yaxis_title="من الشكاوى الحرجة (%)")
    c.plotly_chart(style(f3), use_container_width=True)
    dist = df.groupby(["app_name", "score"]).size().reset_index(name="n")
    dist["pct"] = 100 * dist["n"] / dist.groupby("app_name")["n"].transform("sum")
    f4 = px.bar(dist, x="app_name", y="pct", color=dist["score"].astype(str), title="توزيع التقييمات (%)",
                color_discrete_sequence=["#d85c55", "#df8952", "#c79c36", "#76a94b", "#0f9d7a"],
                category_orders={"color": ["1", "2", "3", "4", "5"]})
    f4.update_layout(xaxis_title="التطبيق", yaxis_title="النسبة المئوية", legend_title_text="عدد النجوم")
    d.plotly_chart(style(f4), use_container_width=True)
    best_rated = summ.loc[summ["avg_rating"].idxmax()]
    least_critical = summ.loc[summ["critical_pct"].idxmin()]
    market_insights = [
        f"{primary}: متوسط التقييم {primary_summary.avg_rating:.2f} من 5، والشكاوى الحرجة {primary_summary.critical_pct:.1f}% "
        f"({int(primary_summary.critical_reviews)} من {int(primary_summary.reviews)} مراجعة)، مقارنة بمتوسط منافسين {competitor_avg:.1f}%.",
        f"أعلى متوسط تقييم هو {best_rated.app_name} ({best_rated.avg_rating:.2f}/5)، وأقل نسبة شكاوى حرجة هي لدى "
        f"{least_critical.app_name} ({least_critical.critical_pct:.1f}%).",
    ]
    if int(primary_summary.critical_reviews) == 0 or float(top_issue["Share of critical reviews (%)"]) == 0:
        market_insights.append("لم تُحدد فئة شكوى بارزة لتطبيقك؛ لا يعني ذلك عدم وجود مشكلات، فقد لا تكفي المراجعات الحرجة.")
    else:
        market_insights.append(
            f"أكثر فئة مطابقة للكلمات المفتاحية في الشكاوى الحرجة لتطبيقك هي "
            f"{ISSUE_LABELS_AR.get(top_issue['Issue'], top_issue['Issue'])} "
            f"({top_issue['Share of critical reviews (%)']:.1f}%)."
        )
    market_insights.append("الخطوة المقترحة: راجعي نصوص الشكاوى الحرجة في الفئة الأبرز، ثم قارنيها بإصدارات التطبيق الأخيرة قبل تحديد سبب المشكلة.")
    render_tab_summary(
        market_insights,
        "هذه مقارنة لعينة المراجعات المتاحة؛ فئات الشكاوى تُطابق كلمات مفتاحية وقد تتداخل، ولا تثبت وحدها سبب المشكلة.",
    )

# ---- Benchmark (Requirement 3) --------------------------------------------
with t2:
    render_tab_intro(
        "يقارن هذا القسم نموذج الانحدار اللوجستي بالغابة العشوائية على جزء اختبار منفصل. الدقة تقيس صحة التوقعات عمومًا، "
        "والإحكام يوضح مدى صحة الإنذارات، والاستدعاء يوضح كم شكوى حرجة اكتشفها النموذج. مصفوفة الالتباس تقارن الفعلي بالمتوقع، "
        "والرسم الأخير يرتب العوامل التي أثرت في النموذج المختار؛ هذه المقاييس تقديرية وقد تختلف على بيانات جديدة."
    )
    if res is None:
        st.error("لا توجد مراجعات حرجة وغير حرجة كافية لتدريب النماذج. زيدي عدد المراجعات أو اختاري تطبيقات أخرى.")
    else:
        st.markdown(f"**تقسيم التدريب والاختبار:** 80/20 مع الحفاظ على نسب الفئات · `random_state=42` · حجم الاختبار = {res['n_test']} مراجعة · أوزان الفئات متوازنة")
        tbl = res["table"].copy()
        tbl["Model"] = tbl["Model"].map(MODEL_LABELS_AR)
        tbl = tbl.rename(columns={
            "Model": "النموذج",
            "Accuracy": "الدقة",
            "Precision": "الإحكام",
            "Recall": "الاستدعاء",
        })
        st.dataframe(
            tbl.style.format({"الدقة": "{:.3f}", "الإحكام": "{:.3f}", "الاستدعاء": "{:.3f}"}).highlight_max(subset=["الدقة", "الإحكام", "الاستدعاء"], color="#dff3ea"),
            use_container_width=True, hide_index=True,
        )
        st.markdown(f'<div class="banner good">🏆 تم اختيار <b>{MODEL_LABELS_AR[res["best"]]}</b> تلقائيًا لأنه حقق أعلى <b>استدعاء</b>. '
                    'فقدان شكوى حرجة فعلية أخطر من إطلاق إنذار زائد؛ لذلك نُعطي الاستدعاء أولوية على الدقة.</div>', unsafe_allow_html=True)
        cc = st.columns(2)
        for col, (name, cm) in zip(cc, res["cms"].items()):
            fig = px.imshow(cm, text_auto=True, x=["غير حرجة", "حرجة"], y=["غير حرجة", "حرجة"],
                            color_continuous_scale=["#e8f5ef", "#0f9d7a"],
                            title=f"مصفوفة الالتباس · {MODEL_LABELS_AR[name]}")
            fig.update_layout(xaxis_title="التصنيف المتوقع", yaxis_title="التصنيف الفعلي", coloraxis_showscale=False)
            col.plotly_chart(style(fig, 340), use_container_width=True)
        imp = feature_importance(res)
        fi = px.bar(imp, x="Importance", y="Feature", orientation="h",
                    title=f"أهم العوامل المؤثرة في الشكاوى ({MODEL_LABELS_AR[res['best']]})")
        fi.update_layout(xaxis_title="الأهمية", yaxis_title="الميزة")
        fi.update_traces(marker_color=ACCENT)
        st.plotly_chart(style(fi, 360), use_container_width=True)
        best_row = res["table"].loc[res["table"]["Model"] == res["best"]].iloc[0]
        best_confusion = res["cms"][res["best"]]
        false_positive = int(best_confusion[0, 1])
        false_negative = int(best_confusion[1, 0])
        true_positive = int(best_confusion[1, 1])
        top_features = "، ".join(feature_importance(res).tail(3)["Feature"].tolist())
        benchmark_insights = [
            f"الأفضل في اكتشاف الشكاوى ضمن عينة الاختبار هو {MODEL_LABELS_AR[res['best']]}: "
            f"اكتشف {true_positive} من {true_positive + false_negative} شكوى حرجة (استدعاء {best_row['Recall']:.1%}).",
            f"أخطأ النموذج في تفويت {false_negative} شكوى حرجة، وأطلق {false_positive} إنذارًا على مراجعات غير حرجة؛ "
            "راجعي هذه الحالات لتوازني بين عدم تفويت الشكاوى وكثرة الإنذارات.",
            f"أكثر العوامل تأثيرًا في تنبؤ النموذج هي: {top_features}. هذه مؤشرات على ما استخدمه النموذج، وليست دليلًا على أسباب الشكاوى.",
        ]
        benchmark_footnote = (
            f"الأرقام محسوبة على {res['n_test']} مراجعة اختبار فقط؛ تحققي من الأداء على مراجعات جديدة قبل الاعتماد على النموذج."
        )
    if res is None:
        benchmark_insights = [
            "لم تتوفر أعداد كافية من المراجعات الحرجة وغير الحرجة لتدريب النموذج ومقارنة أدائه.",
            "اجمعي مراجعات إضافية من الفئتين، ثم أعيدي التحليل؛ يمكن مع ذلك استخدام تبويبي السوق والبيانات لفهم العينة الحالية.",
        ]
        benchmark_footnote = "عدم توفر نموذج لا يعني عدم وجود شكاوى؛ بل يعني أن العينة الحالية لا تسمح بتقييم آلي موثوق."
    render_tab_summary(benchmark_insights, benchmark_footnote)

# ---- Live triage (Requirement 4) ------------------------------------------
with t3:
    render_tab_intro(
        "أدخلي نص مراجعة جديدة، وعدد الإعجابات وساعة النشر إن توفرت، ثم اضغطي «حلّلي مستوى الخطورة». "
        "يعرض المؤشر احتمال تصنيفها شكوى حرجة، ويقسمه إلى منخفض (أقل من 35%) أو متوسط (35% إلى أقل من 65%) أو مرتفع (65% فأكثر). "
        "التوصيات تساعد على المتابعة لكنها لا تثبت صحة الشكوى؛ راجعي النص يدويًا."
    )
    triage_result = None
    if res is None:
        st.error("لا يتوفر نموذج مدرّب لهذا الاختيار.")
    else:
        st.markdown(f"اختبري أي مراجعة جديدة باستخدام نموذج **{MODEL_LABELS_AR[res['best']]}**.")
        with st.form("triage"):
            txt = st.text_area("نص المراجعة", height=130, placeholder="يتعطل التطبيق كلما حاولت الدفع! الدعم لا يرد.")
            c1, c2 = st.columns(2)
            likes = c1.number_input("عدد الإعجابات", 0, 10000, 0)
            hour = c2.slider("ساعة النشر", 0, 23, datetime.now().hour)
            sub = st.form_submit_button("حلّلي مستوى الخطورة", type="primary")
        if sub:
            if not txt.strip():
                st.warning("أدخلي نص المراجعة أولًا.")
            else:
                X = pd.DataFrame([text_features(txt, likes, hour)])[FEATURES]
                p = float(res["models"][res["best"]].predict_proba(X)[0, 1])
                cls, label, action = risk_level(p)
                triage_result = (p, label, action)
                g, m = st.columns([1, 1.3])
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number={"suffix": "%"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#334155"},
                           "steps": [{"range": [0, 35], "color": "#dff3ea"}, {"range": [35, 65], "color": "#fff1c9"}, {"range": [65, 100], "color": "#fde1df"}]},
                    title={"text": "احتمال أن تكون الشكوى حرجة"}))
                g.plotly_chart(style(gauge, 300), use_container_width=True)
                m.markdown(f'<div class="risk {cls}"><b>{label}</b><br>{action}</div>', unsafe_allow_html=True)
                m.markdown("**إجراءات مقترحة**")
                for r in recommendations(txt):
                    m.markdown(r)
                if p >= 0.65:
                    m.markdown("• أنشئي تذكرة بأولوية قصوى وأبلغي مديرة المنتج.")
                other = [n for n in res["models"] if n != res["best"]][0]
                po = float(res["models"][other].predict_proba(X)[0, 1])
                m.caption(f"مقارنة بالنموذج الآخر · {MODEL_LABELS_AR[other]}: {po * 100:.1f}%")
    if triage_result:
        triage_probability, triage_label, triage_action = triage_result
        triage_insights = [
            f"قدّر النموذج احتمال كون المراجعة حرجة بـ{triage_probability:.1%} وصنّف مستوى الخطورة بأنه {triage_label}.",
            f"الإجراء المقترح: {triage_action}",
            "راجعي نص المراجعة وسياقها يدويًا، ثم أحِيليها للفريق المختص إذا تأكدت المشكلة.",
        ]
        triage_footnote = "هذا تقدير آلي للمراجعة المدخلة وليس تأكيدًا لصحتها أو بديلًا عن التحقق البشري."
    elif res is None:
        triage_insights = ["لا يمكن تقدير خطورة مراجعة جديدة قبل توفر نموذج مدرّب؛ راجعي نتائج السوق والبيانات حاليًا."]
        triage_footnote = "التنبؤ يحتاج بيانات كافية من مراجعات حرجة وغير حرجة."
    else:
        triage_insights = [
            f"النموذج الحالي هو {MODEL_LABELS_AR[res['best']]}. أدخلي نص مراجعة واضغطي «حلّلي مستوى الخطورة» لعرض التقدير والإجراء.",
            "استخدمي النتيجة لترتيب أولوية المراجعة، ثم تحققي من النص قبل اتخاذ إجراء أو التواصل مع المستخدم.",
        ]
        triage_footnote = "الاحتمال مؤشر آلي مساعد؛ لا يثبت صحة الادعاء ولا يعوّض مراجعة الحالة يدويًا."
    render_tab_summary(triage_insights, triage_footnote)

# ---- Executive report (Requirement 5) --------------------------------------
with t4:
    render_tab_intro(
        "أنشئي تقريرًا يلخص المقارنة وفئات الشكاوى للعينة الحالية. عند توفر مفتاح Gemini الاختياري يستخدمه التقرير؛ "
        "وإلا يظهر ملخص محلي دون إنشاء محتوى بالذكاء الاصطناعي. يمكنك تنزيل البيانات المنظفة CSV، "
        "وبعد إنشاء التقرير تنزيله بصيغة PDF أو TXT."
    )
    key = get_api_key()
    st.markdown("أنشئي تقريرًا مقارنًا باللغة العربية باستخدام **Gemini Flash**.")
    if st.button("✨ إنشاء التقرير التنفيذي", type="primary"):
        with st.spinner("جارٍ تحليل البيانات…"):
            try:
                if not key:
                    raise ValueError("no key")
                st.session_state.report = gemini_report(df, summ, issues, primary, key)
            except Exception as e:
                st.session_state.report = offline_report(df, summ, issues, primary)
                st.warning("تعذّر استخدام Gemini (تحققي من المفتاح)؛ يُعرض ملخص محلي بدلًا منه." if key else "لم يُعثر على مفتاح Gemini؛ يُعرض ملخص محلي بدلًا منه.")
    cleaned_csv = cleaned_reviews_table(df).to_csv(index=False).encode("utf-8-sig")
    if st.session_state.report:
        with st.container(key="executive-report", border=True):
            st.markdown(st.session_state.report)
        try:
            report_pdf = build_executive_pdf(
                st.session_state.report,
                primary,
                R.get("country", "غير محدد"),
                len(df),
            )
        except PDFReportError as exc:
            st.error(f"تعذّر إنشاء نسخة PDF: {exc}")
            report_pdf = None

        download_columns = st.columns(3)
        with download_columns[0]:
            st.download_button(
                "⬇️ التقرير (TXT)",
                st.session_state.report,
                "executive_report.txt",
                "text/plain; charset=utf-8",
            )
        with download_columns[1]:
            if report_pdf is not None:
                st.download_button(
                    "⬇️ التقرير المنسق (PDF)",
                    report_pdf,
                    "rasd_executive_report.pdf",
                    "application/pdf",
                )
        with download_columns[2]:
            st.download_button(
                "⬇️ البيانات المنظفة (CSV)",
                cleaned_csv,
                "cleaned_reviews.csv",
                "text/csv; charset=utf-8",
            )
        report_insights = [
            "أُنشئ التقرير أعلاه من عينة المراجعات الحالية؛ ابدئي بالملخص التنفيذي ثم رتّبي الأولويات حسب الأثر والجهد.",
            report_comparison_text,
            report_issue_text,
            "حوّلي الأولوية الأعلى إلى مهمة للفريق، وحددي مسؤولًا ومؤشر نجاح وموعدًا لمراجعة النتيجة.",
        ]
    else:
        report_insights = [
            report_comparison_text,
            report_issue_text,
            "أنشئي التقرير للحصول على ترتيب الأولويات وخطة العمل؛ عند غياب مفتاح Gemini يظهر ملخص محلي أقصر.",
        ]
        st.download_button(
            "⬇️ تنزيل البيانات المنظفة (CSV)",
            cleaned_csv,
            "cleaned_reviews.csv",
            "text/csv; charset=utf-8",
        )
    render_tab_summary(
        report_insights,
        "استخدمي المقترحات كبداية للتحقق؛ التقرير لا يثبت أسباب المشكلات ولا يتجاوز ما تدعمه عينة المراجعات.",
    )

# ---- Data ------------------------------------------------------------------
with t5:
    render_tab_intro(
        "هذا جدول المراجعات التي جُمعت بعد إزالة التكرار وتجهيز المؤشرات. «شكوى حرجة» تعني تقييمًا من نجمة أو نجمتين، "
        "وبقية الأعمدة تلخص خصائص النص والتوقيت. النص الأصلي لا يُترجم؛ استخدمي زر التنزيل لحفظ الجدول بصيغة CSV."
    )
    st.caption("تعرض نصوص المراجعات بلغتها الأصلية كما وردت من Google Play؛ لا تتم ترجمة نص المراجعة تلقائيًا.")
    show = cleaned_reviews_table(df)
    st.dataframe(show, use_container_width=True, height=420)
    st.download_button("⬇️ تنزيل البيانات المنظفة (CSV)", show.to_csv(index=False).encode("utf-8-sig"), "cleaned_reviews.csv", "text/csv; charset=utf-8")
    critical_count = int(df["critical"].sum())
    critical_share = 100 * critical_count / len(df) if len(df) else 0
    most_critical_app = summ.loc[summ["critical_pct"].idxmax()]
    data_insights = [
        f"تتضمن العينة {len(df):,} مراجعة من {len(summ)} تطبيقات؛ {critical_count:,} منها حرجة "
        f"({critical_share:.1f}%) وفق تعريف نجمة أو نجمتين.",
        f"أعلى نسبة شكاوى حرجة في العينة هي لدى {most_critical_app.app_name}: "
        f"{most_critical_app.critical_pct:.1f}% من {int(most_critical_app.reviews)} مراجعة.",
        "للبحث عن حل، ابدئي بقراءة نصوص المراجعات الحرجة المتكررة، وابحثي عن نمط مشترك قبل اقتراح تعديل أو تصعيد.",
    ]
    render_tab_summary(
        data_insights,
        "الجدول يعرض عينة حديثة متاحة من Google Play، والنصوص بلغتها الأصلية؛ لا تمثل بالضرورة جميع المستخدمين.",
    )

# ---- Complaint trend alerts -----------------------------------------------
with t6:
    render_tab_intro(
        "الرسم يبين نسبة المراجعات الحرجة أسبوعيًا. الجدول يقارن آخر 7 أيام بحسب تاريخ أحدث مراجعة بالـ7 أيام السابقة؛ "
        "يلزم 5 مراجعات على الأقل في كل فترة، ويظهر التنبيه إذا زادت النسبة 10 نقاط مئوية أو أكثر. "
        "«بيانات غير كافية» تعني أن المقارنة غير ممكنة، ولا تعني أن الشكاوى مستقرة."
    )
    st.markdown("تابعي تغيّر الشكاوى الحرجة بمرور الوقت لاكتشاف أي ارتفاع مفاجئ.")
    st.caption(
        "يجمع الرسم المراجعات حسب الأسبوع. يقارن الجدول آخر 7 أيام بالسبعة السابقة، "
        "ويشترط 5 مراجعات على الأقل في كل فترة. يظهر التنبيه عند زيادة قدرها 10 نقاط "
        "مئوية أو أكثر؛ وهو إشارة للمراقبة وليس اختبارًا للدلالة الإحصائية."
    )
    weekly_view = weekly.rename(columns={
        "week": "الأسبوع",
        "app_name": "التطبيق",
        "reviews": "عدد المراجعات",
        "critical_pct": "الشكاوى الحرجة (%)",
    })
    trend_fig = px.line(
        weekly_view, x="الأسبوع", y="الشكاوى الحرجة (%)", color="التطبيق", markers=True,
        color_discrete_map=cmap, hover_data=["عدد المراجعات"],
        title="الشكاوى الحرجة حسب الأسبوع",
    )
    trend_fig.update_layout(xaxis_title="الأسبوع", yaxis_title="الشكاوى الحرجة (%)")
    trend_fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(style(trend_fig), use_container_width=True)
    comparisons_view = comparisons.rename(columns=TREND_COLUMN_LABELS_AR).copy()
    comparisons_view["الحالة"] = comparisons_view["الحالة"].replace({
        "Alert: complaints rising": "تنبيه: ارتفاع الشكاوى",
        "Slight increase": "ارتفاع طفيف",
        "Stable or decreasing": "مستقرة أو في انخفاض",
    })
    comparisons_view.loc[
        comparisons_view["الحالة"].str.startswith("Insufficient data"),
        "الحالة",
    ] = "بيانات غير كافية (يلزم 5 مراجعات على الأقل لكل فترة)"
    st.dataframe(
        comparisons_view.style.format(
            {
                "الشكاوى الحرجة سابقًا (%)": "{:.1f}",
                "الشكاوى الحرجة حاليًا (%)": "{:.1f}",
                "التغير (نقطة مئوية)": "{:+.1f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )
    alerts = comparisons[comparisons["Status"] == "Alert: complaints rising"]
    if not alerts.empty:
        for _, alert in alerts.iterrows():
            st.warning(
                f"{alert['App']}: ارتفعت الشكاوى الحرجة بمقدار "
                f"{alert['Change (percentage points)']:.1f} نقطة مئوية. "
                "راجعي التحديثات الأخيرة وملاحظات المستخدمين."
            )
    elif comparisons["Status"].str.startswith("Insufficient").any():
        st.info(
            "لم يصدر تنبيه. لا يمكن اعتبار قلة المراجعات دليلًا على استقرار مستوى الشكاوى."
        )
    else:
        st.success("لم يسجل أي تطبيق ارتفاعًا في الشكاوى الحرجة يبلغ حد التنبيه أو يتجاوزه.")
    trend_insights = []
    for _, row in comparisons.iterrows():
        if row["Status"] == "Alert: complaints rising":
            trend_insights.append(
                f"{row['App']}: ارتفاع بمقدار {row['Change (percentage points)']:.1f} نقطة مئوية؛ "
                "راجعي الشكاوى والإصدارات الأخيرة لهذا التطبيق."
            )
        elif row["Status"].startswith("Insufficient"):
            trend_insights.append(f"{row['App']}: المراجعات غير كافية لمقارنة الفترتين؛ اجمعي بيانات أكثر قبل الحكم.")
        elif row["Status"] == "Slight increase":
            trend_insights.append(
                f"{row['App']}: ارتفاع طفيف قدره {row['Change (percentage points)']:.1f} نقطة مئوية؛ "
                "راقبي الفترة التالية ولا تعتبريه تنبيهًا مؤكدًا."
            )
    if not trend_insights:
        trend_insights.append("لم يظهر ارتفاع يبلغ حد التنبيه في الفترات القابلة للمقارنة؛ تابعي المؤشر دوريًا.")
    render_tab_summary(
        trend_insights,
        "تحتاج كل فترة إلى خمس مراجعات على الأقل، والتنبيه يبدأ عند زيادة 10 نقاط مئوية؛ المقارنة إشارة متابعة وليست إثباتًا إحصائيًا.",
    )
