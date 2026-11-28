import re

import pandas as pd
import streamlit as st

from predictor import load_bundle, predict, risk_level

st.set_page_config(page_title="Home Credit Risk", page_icon="🏦", layout="wide")

# =====================================================
# 1. TEXTS  (key: (arabic, english))
# =====================================================

TXT = {
    "title": ("تقييم مخاطر التعثر في السداد", "Loan Default Risk Assessment"),
    "subtitle": ("نظام ذكي لتقييم احتمالية تعثر العملاء في سداد القروض",
                 "An intelligent system for estimating the probability of loan default"),
    "model_info": ("معلومات النموذج", "Model Information"),
    "auc": ("ROC-AUC", "Validation ROC-AUC"),
    "threshold": ("حد الخطورة المرتفعة", "High-Risk Threshold"),
    "tab1": ("👤 عميل واحد", "👤 Single Applicant"),
    "tab2": ("📁 ملف CSV", "📁 CSV File"),
    "personal": ("البيانات الشخصية والمالية", "Personal & Financial Information"),
    "contract": ("نوع القرض", "Contract Type"),
    "gender": ("النوع", "Gender"),
    "income_type": ("مصدر الدخل", "Income Type"),
    "education": ("المستوى التعليمي", "Education Level"),
    "family": ("الحالة الاجتماعية", "Family Status"),
    "housing": ("نوع السكن", "Housing Type"),
    "occupation": ("الوظيفة", "Occupation"),
    "organization": ("نوع جهة العمل", "Organization Type"),
    "subtype": ("التصنيف الفرعي", "Sub-type"),
    "type_word": ("النوع", "Type"),
    "region": ("تقييم المنطقة", "Region Rating"),
    "age": ("العمر بالسنوات", "Age (Years)"),
    "income": ("إجمالي الدخل السنوي", "Total Annual Income"),
    "credit": ("قيمة القرض", "Credit Amount"),
    "annuity": ("قيمة القسط السنوي", "Annual Annuity"),
    "goods": ("سعر السلع الممولة", "Goods Price"),
    "children": ("عدد الأطفال", "Number of Children"),
    "family_members": ("عدد أفراد الأسرة", "Family Members"),
    "employed": ("سنوات العمل", "Years Employed"),
    "car_age": ("عمر السيارة بالسنوات", "Car Age (Years)"),
    "no_job": ("لا يعمل / متقاعد", "Unemployed / Retired"),
    "has_car": ("يمتلك سيارة", "Owns a Car"),
    "work_phone": ("يمتلك هاتف عمل", "Has Work Phone"),
    "external_scores": ("التقييمات الخارجية", "External Credit Scores"),
    "external_desc": ("ألغِ تحديد الخانة إذا كانت القيمة غير متوفرة.",
                      "Uncheck the box if a score is unavailable."),
    "external_score": ("التقييم الخارجي", "External Score"),
    "available": ("متاح", "Available"),
    "extra": ("تفاصيل إضافية (اختياري)", "Additional Details (Optional)"),
    "use_extra": ("استخدام التفاصيل الإضافية", "Use additional details"),
    "registration": ("سنوات منذ التسجيل", "Years Since Registration"),
    "id_published": ("سنوات منذ إصدار الهوية", "Years Since ID Published"),
    "phone_change": ("سنوات منذ تغيير الهاتف", "Years Since Phone Change"),
    "bureau": ("استعلامات مكتب الائتمان (آخر سنة)", "Credit Bureau Requests (Last Year)"),
    "calculate": ("احسب مخاطر التعثر", "Calculate Default Risk"),
    "probability": ("احتمال التعثر", "Default Probability"),
    "risk": ("مستوى الخطورة", "Risk Level"),
    "High": ("مرتفع", "High"),
    "Medium": ("متوسط", "Medium"),
    "Low": ("منخفض", "Low"),
    "High_msg": ("احتمالية تعثر مرتفعة", "High probability of default"),
    "Medium_msg": ("احتمالية تعثر متوسطة", "Medium probability of default"),
    "Low_msg": ("احتمالية تعثر منخفضة", "Low probability of default"),
    # --- data validation (errors block the calculation, warnings don't) ---
    "e_maternity": ("لا يمكن أن يكون العميل ذكرًا وفي إجازة أمومة.",
                    "An applicant cannot be male and on maternity leave."),
    "e_employed": ("سنوات العمل ({y}) غير ممكنة لعميل عمره {a} سنة.",
                   "Years employed ({y}) is not possible for an applicant aged {a}."),
    "e_income": ("إجمالي الدخل يجب أن يكون أكبر من صفر.", "Income must be greater than zero."),
    "e_credit": ("قيمة القرض يجب أن تكون أكبر من صفر.", "Credit amount must be greater than zero."),
    "e_family": ("عدد أفراد الأسرة ({f}) يجب ألا يقل عن عدد الأطفال + العميل نفسه ({c}+1).",
                 "Family members ({f}) must be at least children + the applicant ({c}+1)."),
    "e_days": ("«{n}» ({y} سنة) أكبر من عمر العميل ({a}).",
               "'{n}' ({y} years) is greater than the applicant's age ({a})."),
    "w_notworking": ("مصدر الدخل «{i}» يعني غالبًا أن العميل لا يعمل، فعّل «لا يعمل / متقاعد».",
                     "Income type '{i}' usually means the applicant is not working. Consider ticking 'Unemployed / Retired'."),
    "w_working": ("حددت أن العميل لا يعمل، لكن مصدر الدخل «{i}» يدل على عمل.",
                  "Marked as not working, but income type '{i}' implies employment."),
    "w_edu": ("العمر ({a}) صغير بالنسبة للمستوى التعليمي المختار.",
              "Age ({a}) is low for the selected education level."),
    "w_pension": ("متقاعد بعمر {a} سنة غير معتاد، راجع البيانات.",
                  "A pensioner aged {a} is unusual, please double-check."),
    "w_car": ("عمر السيارة ({c}) أكبر من المدة منذ بلوغ العميل 18 سنة.",
              "Car age ({c}) exceeds the years since the applicant turned 18."),
    "w_ratio": ("قيمة القرض أكبر من 20 ضعف الدخل السنوي، راجع الأرقام.",
                "Credit amount is more than 20x the annual income, please double-check."),
    "w_annuity": ("القسط السنوي أكبر من إجمالي الدخل السنوي، راجع الأرقام.",
                  "Annual annuity is larger than the annual income, please double-check."),
    # --- CSV tab ---
    "csv_desc": ("ارفع ملف CSV يحتوي على بيانات العملاء بنفس أعمدة بيانات التدريب.",
                 "Upload a CSV file with applicant data using the same columns as the training data."),
    "upload": ("ارفع ملف CSV", "Upload CSV File"),
    "count": ("عدد العملاء", "Number of Applicants"),
    "preview": ("معاينة البيانات", "Data Preview"),
    "run_all": ("تحليل جميع العملاء", "Predict for All Applicants"),
    "done": ("تم تحليل جميع العملاء بنجاح!", "All applicants were analyzed successfully!"),
    "results": ("نتائج التوقع", "Prediction Results"),
    "distribution": ("توزيع مستويات الخطورة", "Risk Level Distribution"),
    "download": ("تحميل النتائج", "Download Predictions"),
    "empty": ("الملف فارغ.", "The uploaded file is empty."),
    "err_csv": ("خطأ أثناء قراءة الملف", "Error while reading the file"),
    "err_pred": ("خطأ أثناء التنبؤ", "Prediction error"),
    "err_model": ("خطأ أثناء تحميل النموذج", "Error while loading the model"),
    "footer": ("نظام تقييم مخاطر القروض باستخدام التعلم الآلي",
               "Loan risk assessment powered by machine learning"),
}

CAT_AR = {
    "Cash loans": "قرض نقدي", "Revolving loans": "قرض متجدد",
    "M": "ذكر", "F": "أنثى", "XNA": "غير محدد", "Unknown": "غير معروف",
    "Working": "يعمل", "State servant": "موظف حكومي",
    "Commercial associate": "موظف بالقطاع التجاري", "Pensioner": "متقاعد",
    "Unemployed": "عاطل عن العمل", "Student": "طالب", "Businessman": "رجل أعمال",
    "Maternity leave": "إجازة أمومة",
    "Higher education": "تعليم عالٍ", "Secondary / secondary special": "تعليم ثانوي",
    "Incomplete higher": "تعليم عالٍ غير مكتمل", "Lower secondary": "تعليم إعدادي",
    "Academic degree": "درجة أكاديمية",
    "Married": "متزوج", "Single / not married": "أعزب", "Civil marriage": "زواج مدني",
    "Widow": "أرمل", "Separated": "منفصل",
    "House / apartment": "منزل / شقة", "Rented apartment": "شقة إيجار",
    "With parents": "مع الوالدين", "Municipal apartment": "سكن بلدي",
    "Office apartment": "سكن مكتبي", "Co-op apartment": "سكن تعاوني",
    "Accountants": "محاسبون", "Cleaning staff": "عمال نظافة", "Cooking staff": "عمال مطبخ",
    "Core staff": "موظفون أساسيون", "Drivers": "سائقون", "HR staff": "موارد بشرية",
    "High skill tech staff": "متخصصون تقنيون", "IT staff": "تقنية المعلومات",
    "Laborers": "عمال", "Low-skill Laborers": "عمالة منخفضة المهارة", "Managers": "مديرون",
    "Medicine staff": "طاقم طبي", "Private service staff": "خدمات خاصة",
    "Realty agents": "وكلاء عقارات", "Sales staff": "مبيعات", "Secretaries": "سكرتارية",
    "Security staff": "أفراد أمن", "Waiters/barmen staff": "نُدُل",
    "Advertising": "إعلان", "Agriculture": "زراعة", "Bank": "بنك", "Cleaning": "نظافة",
    "Construction": "إنشاءات", "Culture": "ثقافة", "Electricity": "كهرباء",
    "Emergency": "طوارئ", "Government": "جهة حكومية", "Hotel": "فندق", "Housing": "إسكان",
    "Insurance": "تأمين", "Kindergarten": "روضة أطفال", "Legal Services": "خدمات قانونية",
    "Medicine": "طب", "Military": "عسكري", "Mobile": "اتصالات محمولة", "Other": "أخرى",
    "Police": "شرطة", "Postal": "بريد", "Religion": "مؤسسة دينية", "Restaurant": "مطعم",
    "School": "مدرسة", "Security": "أمن", "Security Ministries": "وزارات أمنية",
    "Self-employed": "عمل حر", "Services": "خدمات", "Telecom": "اتصالات",
    "University": "جامعة",
    # مجموعات الأنواع المرقمة (Business Entity Type 1/2/3 ...)
    "Business Entity": "كيان تجاري", "Industry": "صناعة", "Trade": "تجارة", "Transport": "نقل",
}

# اختيارات تظهر دايمًا في آخر القائمة
LAST = {"Other", "XNA", "Unknown"}

# قيم افتراضية منطقية بدل أول عنصر في الترتيب الأبجدي
DEFAULTS = {
    "NAME_CONTRACT_TYPE": "Cash loans", "CODE_GENDER": "F", "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Secondary / secondary special", "NAME_FAMILY_STATUS": "Married",
    "NAME_HOUSING_TYPE": "House / apartment", "OCCUPATION_TYPE": "Laborers",
}

# "Industry: type 7" / "Business Entity Type 3" -> (group, number)
TYPED = re.compile(r"^(.+?):? ?[Tt]ype (\d+)$")

# =====================================================
# 2. LANGUAGE & THEME
# =====================================================

st.session_state.setdefault("lang", "ar")
st.session_state.setdefault("theme", "System")

_, c_lang, c_theme = st.columns([5, 2, 2])
c_lang.selectbox("اللغة / Language", ["ar", "en"], key="lang",
                 format_func=lambda x: "عربي" if x == "ar" else "English")

IS_AR = st.session_state.lang == "ar"
t = {k: v[0 if IS_AR else 1] for k, v in TXT.items()}

# label والنصوص ثابتة (ثنائية اللغة) عشان الـ widget ما يتغيرش مع تغيير اللغة
THEME_NAMES = {"System": "💻 تلقائي / System", "Light": "☀️ أبيض / Light", "Dark": "🌙 أسود / Dark"}
c_theme.selectbox("المظهر / Appearance", list(THEME_NAMES), key="theme",
                  format_func=THEME_NAMES.get)
theme = st.session_state.theme if st.session_state.theme in THEME_NAMES else "System"


def cat(value):
    return CAT_AR.get(value, value) if IS_AR else value


# =====================================================
# 3. STYLE
# =====================================================

PALETTE = {
    "Light": "--bg:#f4f6fb;--card:#ffffff;--text:#172033;--muted:#64748b;"
             "--border:#dbe3ef;--accent:#2563eb;--input:#ffffff;--outline:#94a3b8;--btn:#2563eb;",
    "Dark": "--bg:#0b1220;--card:#0f1a2b;--text:#f8fafc;--muted:#a9b8cf;"
            "--border:#e2e8f0;--accent:#6aa5ff;--input:#101b2d;--outline:#e2e8f0;--btn:#2563eb;",
}

# الجداول والرسوم بتتلون من ثيم Streamlit الفاتح، فنقلبها في الدارك
INVERT = '[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"] { filter: invert(1) hue-rotate(180deg); }'

if theme == "System":  # يتبع إعداد الجهاز/المتصفح تلقائيًا
    root_css = (f":root {{ {PALETTE['Light']} color-scheme: light dark; }}"
                f"@media (prefers-color-scheme: dark) {{ :root {{ {PALETTE['Dark']} }} {INVERT} }}")
else:
    root_css = f":root {{ {PALETTE[theme]} color-scheme: {theme.lower()}; }}"
    if theme == "Dark":
        root_css += INVERT

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');

{root_css}

/* خط عربي جميل - بدون لمس أيقونات Streamlit */
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
.stApp input, .stApp button, .stApp textarea {{
    font-family: 'Cairo', sans-serif;
}}

/* إصلاح الأيقونات: لازم تاخد خط Material Symbols */
[data-testid="stIconMaterial"], .material-symbols-rounded {{
    font-family: 'Material Symbols Rounded' !important;
}}

.stApp {{ background: var(--bg); color: var(--text); }}
[data-testid="stMain"], section.main, [data-testid="stSidebar"] > div {{ direction: {"rtl" if IS_AR else "ltr"}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: var(--card); border-inline-end: 1px solid var(--border); }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
footer {{ visibility: hidden; }}

.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stWidgetLabel"] *, [data-testid="stMetricValue"] * {{
    color: var(--text); text-align: {"right" if IS_AR else "left"};
}}
[data-testid="stCaptionContainer"] *, [data-testid="stMetricLabel"] * {{ color: var(--muted) !important; }}

/* بطاقات */
[data-testid="stExpander"], [data-testid="stMetric"],
[data-testid="stFileUploader"] section, [data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
}}
[data-testid="stMetric"] {{ padding: 14px 18px; }}

/* مدخلات */
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-testid="stNumberInput"] button {{
    background: var(--input) !important; color: var(--text) !important;
    border-color: var(--border) !important; border-radius: 10px !important;
}}
[data-baseweb="popover"] *, [data-baseweb="menu"] {{ background: var(--card) !important; color: var(--text) !important; }}

/* رفع الملفات: خلفية سوداء + إطار أبيض + كلام أبيض */
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploader"] section {{
    background: var(--card) !important; border: 1px dashed var(--outline) !important; border-radius: 14px;
}}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploader"] section * {{ color: var(--text) !important; }}
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploader"] section button {{
    background: var(--input) !important; border: 1px solid var(--outline) !important;
}}
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"] {{
    background: var(--card) !important; border: 1px solid var(--outline) !important; border-radius: 10px;
}}
[data-testid="stFileUploaderFile"] *, [data-testid="stFileChip"] * {{ color: var(--text) !important; }}

/* رسائل التنبيه (info / success / warning / error): خلفية داكنة + إطار + كلام واضح */
[data-baseweb="notification"], [data-testid="stAlertContainer"] {{
    background: var(--card) !important; border: 1px solid var(--outline) !important; border-radius: 12px !important;
}}
[data-testid="stAlertContainer"] [data-baseweb="notification"] {{ border: none !important; background: transparent !important; }}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {{ color: var(--text) !important; }}

/* حلقة الفوكس الحمرا بتاعة Streamlit */
div.stButton > button:focus, div.stButton > button:focus-visible,
div.stDownloadButton > button:focus, div.stDownloadButton > button:focus-visible {{
    outline: 2px solid var(--outline) !important; box-shadow: none !important;
}}

/* خطوط فاصلة وإطارات بيضا بدل الرمادي */
hr {{ border-color: var(--outline) !important; opacity: .6; }}
[data-baseweb="checkbox"] > span:first-of-type {{ border-color: var(--outline) !important; }}
[data-baseweb="select"] div {{ background-color: var(--input) !important; }}
[data-baseweb="select"] svg {{ fill: var(--text) !important; }}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within {{ border-color: var(--outline) !important; box-shadow: none !important; }}
[data-baseweb="tab-highlight"] {{ background-color: var(--accent) !important; }}
[data-baseweb="tab-border"] {{ background-color: var(--border) !important; }}

/* تبويبات */
button[role="tab"] p {{ color: var(--muted) !important; font-weight: 600; }}
button[role="tab"][aria-selected="true"] p {{ color: var(--accent) !important; }}

/* أزرار */
div.stButton > button, div.stDownloadButton > button {{
    width: 100%; min-height: 46px; border-radius: 10px; font-weight: 700;
    background: var(--card); border: 1px solid var(--border);
}}
button[kind="primary"] {{ background: var(--btn) !important; border: 1px solid var(--outline) !important; }}
button[kind="primary"] * {{ color: #fff !important; }}
button[kind="primary"]:disabled {{ opacity: .45; }}

/* الهيدر */
.hero {{
    background: linear-gradient(135deg, #1e3a8a, #2563eb 60%, #38bdf8);
    border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
}}
.hero h1, .hero p {{ color: #fff !important; margin: 0; }}
.hero p {{ opacity: .88; margin-top: 6px; }}

/* نتيجة التوقع */
.result {{ background: var(--card); border: 2px solid; border-radius: 18px; padding: 24px; text-align: center; margin-top: 16px; }}
.result .big {{ font-size: 3.2rem; font-weight: 700; line-height: 1.1; }}
.result .lbl {{ color: var(--muted); }}
.result .badge {{
    display: inline-block; margin: 8px 0 10px; padding: 8px 40px;
    border-radius: 999px; color: #fff; font-size: 2.3rem; font-weight: 700;
}}

/* موبايل */
@media (max-width: 640px) {{
    .block-container {{ padding: 1rem .8rem; }}
    .hero {{ padding: 18px; }}
    .hero h1 {{ font-size: 1.5rem; }}
    .hero p {{ font-size: .9rem; }}
    .result .big {{ font-size: 2.4rem; }}
    .result .badge {{ font-size: 1.7rem; padding: 6px 28px; }}
}}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. LOAD MODEL
# =====================================================


@st.cache_resource
def get_bundle():
    return load_bundle("model.joblib")


try:
    bundle = get_bundle()
    cats, threshold, val_auc = bundle["categories"], bundle["threshold"], bundle["val_auc"]
except Exception as e:
    st.error(f"{t['err_model']}: {e}")
    st.stop()

# =====================================================
# 5. SIDEBAR + HEADER + RESULT CARD
# =====================================================

st.sidebar.title("🏦 " + t["model_info"])
st.sidebar.metric(t["auc"], f"{val_auc:.4f}")
st.sidebar.metric(t["threshold"], f"{threshold:.2f}")

st.markdown(f'<div class="hero"><h1>🏦 {t["title"]}</h1><p>{t["subtitle"]}</p></div>',
            unsafe_allow_html=True)

RISK_COLOR = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a"}


def show_result(prob):
    risk = risk_level(prob, threshold)
    color = RISK_COLOR[risk]
    # بدون إيموجي: الكلمة نفسها داخل شارة ملونة كبيرة
    st.markdown(f"""
    <div class="result" style="border-color:{color}">
        <div class="big" style="color:{color}">{prob:.1%}</div>
        <div class="lbl">{t['probability']}</div>
        <div class="lbl" style="margin-top:14px">{t['risk']}</div>
        <div class="badge" style="background:{color}">{t[risk]}</div>
        <div class="lbl">{t[risk + '_msg']}</div>
    </div>""", unsafe_allow_html=True)
    st.progress(min(max(float(prob), 0.0), 1.0))


# =====================================================
# 6. DROPDOWN HELPERS
# =====================================================


def pick(col, label, key):
    """قائمة مرتبة أبجديًا، و(Other / XNA / Unknown) في الآخر."""
    opts = sorted(cats[key], key=lambda v: (v in LAST, cat(v)))
    default = DEFAULTS.get(key)
    return col.selectbox(t[label], opts, format_func=cat,
                         index=opts.index(default) if default in opts else 0)


def group_label(g):
    return CAT_AR.get(g, g) if IS_AR else g


def pick_organization(col_group, col_sub):
    """الأنواع المرقمة (Industry: type 1..13) تتجمع تحت اسم واحد، ولما يختارها تظهر أرقامها."""
    groups = {}
    for v in cats["ORGANIZATION_TYPE"]:
        m = TYPED.match(v)
        groups.setdefault(m.group(1) if m else v, {})[m.group(2) if m else None] = v

    names = sorted(groups, key=lambda g: (g in LAST, group_label(g)))
    g = col_group.selectbox(t["organization"], names, format_func=group_label,
                            index=names.index("Business Entity") if "Business Entity" in names else 0)
    subs = groups[g]

    if None in subs:  # مفيش أنواع فرعية
        col_sub.selectbox(t["subtype"], ["—"], disabled=True)
        return subs[None]

    nums = sorted(subs, key=int)
    n = col_sub.selectbox(t["subtype"], nums,
                          index=nums.index("3") if "3" in nums else 0,
                          format_func=lambda x: f"{t['type_word']} {x}")
    return subs[n]


# =====================================================
# 7. TABS
# =====================================================

tab1, tab2 = st.tabs([t["tab1"], t["tab2"]])

# ---------------- Single applicant ----------------

NOT_WORKING = {"Pensioner", "Unemployed", "Student"}
WORKING = {"Working", "State servant", "Commercial associate", "Businessman"}

with tab1:
    st.subheader(t["personal"])

    with st.container(border=True):
        c = st.columns(3)
        contract = pick(c[0], "contract", "NAME_CONTRACT_TYPE")
        gender = pick(c[1], "gender", "CODE_GENDER")
        income_type = pick(c[2], "income_type", "NAME_INCOME_TYPE")
        education = pick(c[0], "education", "NAME_EDUCATION_TYPE")
        family = pick(c[1], "family", "NAME_FAMILY_STATUS")
        housing = pick(c[2], "housing", "NAME_HOUSING_TYPE")
        occupation = pick(c[0], "occupation", "OCCUPATION_TYPE")
        organization = pick_organization(c[1], c[2])

        st.divider()

        k = st.columns(3)
        no_job = k[0].checkbox(t["no_job"])
        has_car = k[1].checkbox(t["has_car"])
        work_phone = k[2].checkbox(t["work_phone"])

        n = st.columns(3)
        age = n[0].number_input(t["age"], 18, 80, 40)
        income = n[1].number_input(t["income"], 0.0, 10_000_000.0, 150_000.0, 10_000.0)
        credit = n[2].number_input(t["credit"], 0.0, 10_000_000.0, 500_000.0, 10_000.0)
        annuity = n[0].number_input(t["annuity"], 0.0, 500_000.0, 25_000.0, 1_000.0)
        goods = n[1].number_input(t["goods"], 0.0, 10_000_000.0, 450_000.0, 10_000.0)
        region = n[2].selectbox(t["region"], [1, 2, 3], index=1)
        children = n[0].number_input(t["children"], 0, 20, 0)
        fam_members = n[1].number_input(t["family_members"], 1, 20, 2)
        employed = n[2].number_input(t["employed"], 0.0, 60.0, 5.0, 0.5, disabled=no_job)
        car_age = n[0].number_input(t["car_age"], 0, 80, 5, disabled=not has_car)

        st.divider()
        st.subheader(t["external_scores"])
        st.caption(t["external_desc"])

        ext = []
        for i, col in enumerate(st.columns(3), start=1):
            known = col.checkbox(f"{t['external_score']} {i} - {t['available']}",
                                 value=True, key=f"known_{i}")
            val = col.slider(f"{t['external_score']} {i}", 0.0, 1.0, 0.5, 0.01,
                             key=f"ext_{i}", disabled=not known)
            ext.append(val if known else None)

        with st.expander(t["extra"]):
            use_extra = st.checkbox(t["use_extra"])
            e = st.columns(3)
            reg_years = e[0].number_input(t["registration"], 0.0, 80.0, 10.0)
            id_years = e[1].number_input(t["id_published"], 0.0, 80.0, 8.0)
            phone_years = e[2].number_input(t["phone_change"], 0.0, 20.0, 2.0)
            bureau = e[0].number_input(t["bureau"], 0, 30, 1)

    # ---------- التحقق من صحة البيانات ----------
    errors, warns = [], []
    inc = cat(income_type)

    if gender == "M" and income_type == "Maternity leave":
        errors.append(t["e_maternity"])
    if not no_job and employed > age - 14:
        errors.append(t["e_employed"].format(y=employed, a=age))
    if income <= 0:
        errors.append(t["e_income"])
    if credit <= 0:
        errors.append(t["e_credit"])
    if fam_members < children + 1:
        errors.append(t["e_family"].format(f=fam_members, c=children))
    if use_extra:
        for label, years in (("registration", reg_years), ("id_published", id_years),
                             ("phone_change", phone_years)):
            if years > age:
                errors.append(t["e_days"].format(n=t[label], y=years, a=age))

    if income_type in NOT_WORKING and not no_job:
        warns.append(t["w_notworking"].format(i=inc))
    if no_job and income_type in WORKING:
        warns.append(t["w_working"].format(i=inc))
    if (education == "Higher education" and age < 21) or (education == "Academic degree" and age < 24):
        warns.append(t["w_edu"].format(a=age))
    if income_type == "Pensioner" and age < 45:
        warns.append(t["w_pension"].format(a=age))
    if has_car and car_age > age - 18:
        warns.append(t["w_car"].format(c=car_age))
    if income > 0 and credit > 20 * income:
        warns.append(t["w_ratio"])
    if income > 0 and annuity > income:
        warns.append(t["w_annuity"])

    for msg in errors:
        st.error(msg)
    for msg in warns:
        st.warning(msg)

    if st.button(t["calculate"], type="primary", disabled=bool(errors)):
        payload = {
            "NAME_CONTRACT_TYPE": contract,
            "CODE_GENDER": gender,
            "NAME_INCOME_TYPE": income_type,
            "NAME_EDUCATION_TYPE": education,
            "NAME_FAMILY_STATUS": family,
            "NAME_HOUSING_TYPE": housing,
            "OCCUPATION_TYPE": occupation,
            "ORGANIZATION_TYPE": organization,
            "REGION_RATING_CLIENT": region,
            "CNT_CHILDREN": children,
            "CNT_FAM_MEMBERS": fam_members,
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "AMT_GOODS_PRICE": goods,
            "DAYS_BIRTH": -age * 365,
            "DAYS_EMPLOYED": 365243 if no_job else -employed * 365,
            "FLAG_EMP_PHONE": 0 if no_job else 1,
            "FLAG_WORK_PHONE": int(work_phone),
            "OWN_CAR_AGE": car_age if has_car else None,
            "EXT_SOURCE_1": ext[0],
            "EXT_SOURCE_2": ext[1],
            "EXT_SOURCE_3": ext[2],
        }
        if use_extra:
            payload.update({
                "DAYS_REGISTRATION": -reg_years * 365,
                "DAYS_ID_PUBLISH": -id_years * 365,
                "DAYS_LAST_PHONE_CHANGE": -phone_years * 365,
                "AMT_REQ_CREDIT_BUREAU_YEAR": bureau,
            })
        try:
            show_result(predict(bundle, [payload])[0])
        except Exception as ex:
            st.error(f"{t['err_pred']}: {ex}")

# ---------------- CSV batch ----------------

with tab2:
    st.write(t["csv_desc"])
    uploaded = st.file_uploader(t["upload"], type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as ex:
            st.error(f"{t['err_csv']}: {ex}")
            df = None

        if df is not None and df.empty:
            st.warning(t["empty"])
        elif df is not None:
            st.info(f"{t['count']}: {len(df):,}")
            st.subheader(t["preview"])
            st.dataframe(df.head())

            if st.button(t["run_all"], type="primary"):
                try:
                    probs, bar, size = [], st.progress(0.0), 5000
                    for start in range(0, len(df), size):
                        chunk = df.iloc[start:start + size]
                        probs.extend(predict(bundle, chunk.to_dict(orient="records")))
                        bar.progress(min((start + len(chunk)) / len(df), 1.0))

                    out = pd.DataFrame({
                        t["probability"]: probs,
                        t["risk"]: [t[risk_level(p, threshold)] for p in probs],
                    })
                    if "SK_ID_CURR" in df.columns:
                        out.insert(0, "SK_ID_CURR", df["SK_ID_CURR"].values)

                    st.success(t["done"])
                    st.subheader(t["results"])
                    st.dataframe(out.head(100))

                    st.subheader(t["distribution"])
                    order = [t["High"], t["Medium"], t["Low"]]
                    st.bar_chart(out[t["risk"]].value_counts().reindex(order, fill_value=0))

                    st.download_button(t["download"], out.to_csv(index=False).encode("utf-8-sig"),
                                       file_name="predictions.csv", mime="text/csv")
                except Exception as ex:
                    st.error(f"{t['err_pred']}: {ex}")

st.divider()
st.caption("🏦 " + t["footer"])
