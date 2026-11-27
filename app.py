
import pandas as pd
import streamlit as st

from predictor import load_bundle, predict, risk_level


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Home Credit Risk",
    page_icon="🏦",
    layout="wide"
)


# =====================================================
# LANGUAGE SETTINGS
# =====================================================

if "language" not in st.session_state:
    st.session_state.language = "ar"


def switch_language(lang):
    st.session_state.language = lang


LANG = st.session_state.language
IS_AR = LANG == "ar"


# =====================================================
# TRANSLATIONS
# =====================================================

T = {
    "ar": {
        "title": "تقييم مخاطر التعثر في السداد",
        "subtitle": "نظام ذكي لتقييم احتمالية تعثر العملاء في سداد القروض",
        "language": "لغة التطبيق",
        "arabic": "🇪🇬 العربية",
        "english": "🇬🇧 English",
        "sidebar_title": "الإعدادات",
        "model_info": "معلومات النموذج",
        "auc": "Validation ROC-AUC",
        "threshold": "حد الخطورة المرتفعة",
        "single_tab": "👤 عميل واحد",
        "csv_tab": "📁 ملف CSV",
        "personal_info": "البيانات الشخصية والمالية",
        "contract": "نوع القرض",
        "gender": "النوع",
        "income_type": "مصدر الدخل",
        "education": "المستوى التعليمي",
        "family": "الحالة الاجتماعية",
        "housing": "نوع السكن",
        "occupation": "الوظيفة",
        "organization": "نوع جهة العمل",
        "region": "تقييم المنطقة",
        "age": "العمر بالسنوات",
        "income": "إجمالي الدخل السنوي",
        "credit": "قيمة القرض",
        "annuity": "قيمة القسط السنوي",
        "goods": "سعر السلع الممولة",
        "children": "عدد الأطفال",
        "family_members": "عدد أفراد الأسرة",
        "employed": "سنوات العمل",
        "no_job": "لا يعمل / متقاعد",
        "has_car": "يمتلك سيارة",
        "car_age": "عمر السيارة بالسنوات",
        "work_phone": "يمتلك هاتف عمل",
        "ext_title": "التقييمات الخارجية",
        "ext_desc": "أدخل التقييمات المتاحة، وألغِ تحديد الخانة إذا كانت القيمة غير متوفرة.",
        "available": "متاح",
        "extra": "إدخال تفاصيل إضافية (اختياري)",
        "extra_title": "تفاصيل إضافية",
        "registration": "سنوات منذ التسجيل",
        "id_publish": "سنوات منذ إصدار الهوية",
        "phone_change": "سنوات منذ تغيير الهاتف",
        "bureau": "عدد استعلامات مكتب الائتمان خلال آخر سنة",
        "calculate": "احسب مخاطر التعثر",
        "probability": "احتمال التعثر",
        "risk": "مستوى الخطورة",
        "high": "مرتفع",
        "medium": "متوسط",
        "low": "منخفض",
        "csv_desc": "ارفع ملف CSV يحتوي على بيانات العملاء بنفس الأعمدة المستخدمة في بيانات التدريب أو الاختبار.",
        "upload": "ارفع ملف CSV",
        "customers": "عدد العملاء",
        "preview": "معاينة البيانات",
        "predict_all": "تحليل جميع العملاء",
        "success": "تم تحليل جميع العملاء بنجاح!",
        "distribution": "توزيع مستويات الخطورة",
        "download": "تحميل نتائج التوقع",
        "empty": "الملف فارغ.",
        "csv_error": "حدث خطأ أثناء قراءة الملف",
        "prediction_error": "حدث خطأ أثناء التنبؤ",
        "model_error": "حدث خطأ أثناء تحميل النموذج",
        "footer": "نظام تقييم مخاطر القروض باستخدام Machine Learning",
        "high_message": "احتمالية تعثر مرتفعة",
        "medium_message": "احتمالية تعثر متوسطة",
        "low_message": "احتمالية تعثر منخفضة",
        "result_preview": "معاينة النتائج",
    },

    "en": {
        "title": "Loan Default Risk Assessment",
        "subtitle": "An intelligent system for evaluating the probability of customer loan default",
        "language": "Application Language",
        "arabic": "🇪🇬 العربية",
        "english": "🇬🇧 English",
        "sidebar_title": "Settings",
        "model_info": "Model Information",
        "auc": "Validation ROC-AUC",
        "threshold": "High-Risk Threshold",
        "single_tab": "👤 Single Applicant",
        "csv_tab": "📁 CSV File",
        "personal_info": "Personal & Financial Information",
        "contract": "Contract Type",
        "gender": "Gender",
        "income_type": "Income Type",
        "education": "Education Level",
        "family": "Family Status",
        "housing": "Housing Type",
        "occupation": "Occupation",
        "organization": "Organization Type",
        "region": "Region Rating",
        "age": "Age (Years)",
        "income": "Total Annual Income",
        "credit": "Credit Amount",
        "annuity": "Annual Annuity",
        "goods": "Goods Price",
        "children": "Number of Children",
        "family_members": "Family Members",
        "employed": "Years Employed",
        "no_job": "Unemployed / Retired",
        "has_car": "Owns a Car",
        "car_age": "Car Age (Years)",
        "work_phone": "Has Work Phone",
        "ext_title": "External Credit Scores",
        "ext_desc": "Enter available scores. Uncheck the box if a value is unavailable.",
        "available": "Available",
        "extra": "Enter Additional Details (Optional)",
        "extra_title": "Additional Details",
        "registration": "Years Since Registration",
        "id_publish": "Years Since ID Published",
        "phone_change": "Years Since Phone Change",
        "bureau": "Credit Bureau Requests (Last Year)",
        "calculate": "Calculate Default Risk",
        "probability": "Default Probability",
        "risk": "Risk Level",
        "high": "High",
        "medium": "Medium",
        "low": "Low",
        "csv_desc": "Upload a CSV file containing applicant data with the same columns used in the training or test dataset.",
        "upload": "Upload CSV File",
        "customers": "Number of Applicants",
        "preview": "Data Preview",
        "predict_all": "Predict for All Applicants",
        "success": "All applicants were analyzed successfully!",
        "distribution": "Risk Level Distribution",
        "download": "Download Predictions",
        "empty": "The uploaded file is empty.",
        "csv_error": "Error while reading the file",
        "prediction_error": "Prediction error",
        "model_error": "Error while loading the model",
        "footer": "Loan Risk Assessment System Powered by Machine Learning",
        "high_message": "High probability of default",
        "medium_message": "Medium probability of default",
        "low_message": "Low probability of default",
        "result_preview": "Prediction Results",
    }
}

t = T[LANG]


# =====================================================
# LANGUAGE SWITCHER CSS
# =====================================================

direction = "rtl" if IS_AR else "ltr"
alignment = "right" if IS_AR else "left"

st.markdown(
    f"""
    <style>
    .stApp {{
        direction: {direction};
    }}

    [data-testid="stAppViewContainer"] {{
        direction: {direction};
    }}

    [data-testid="stHeader"] {{
        direction: {direction};
    }}

    [data-testid="stSidebar"] {{
        direction: {direction};
    }}

    [data-testid="stMarkdownContainer"] {{
        direction: {direction};
        text-align: {alignment};
    }}

    [data-testid="stMetric"] {{
        direction: {direction};
        text-align: {alignment};
    }}

    [data-testid="stTextInput"],
    [data-testid="stNumberInput"],
    [data-testid="stSelectbox"],
    [data-testid="stMultiSelect"],
    [data-testid="stFileUploader"] {{
        direction: {direction};
        text-align: {alignment};
    }}

    .main-title {{
        font-size: 30px;
        font-weight: 750;
        text-align: {alignment};
        margin-bottom: 5px;
    }}

    .main-subtitle {{
        color: #8b95a5;
        font-size: 15px;
        text-align: {alignment};
        margin-bottom: 20px;
    }}

    .section-title {{
        font-size: 20px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 12px;
        text-align: {alignment};
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# LANGUAGE SWITCHER - TOP
# =====================================================

top_left, top_space, top_ar, top_en = st.columns(
    [5, 2, 1.5, 1.5]
)

with top_ar:
    st.button(
        "🇪🇬 العربية",
        key="top_ar",
        use_container_width=True,
        type="primary" if IS_AR else "secondary",
        on_click=switch_language,
        args=("ar",)
    )

with top_en:
    st.button(
        "🇬🇧 English",
        key="top_en",
        use_container_width=True,
        type="primary" if not IS_AR else "secondary",
        on_click=switch_language,
        args=("en",)
    )


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def get_bundle():
    return load_bundle("model.joblib")


try:
    bundle = get_bundle()

    cats = bundle["categories"]
    threshold = bundle["threshold"]
    val_auc = bundle["val_auc"]

except Exception as e:
    st.error(f"{t['model_error']}: {e}")
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title(t["sidebar_title"])

st.sidebar.subheader(t["language"])

side_ar, side_en = st.sidebar.columns(2)

with side_ar:
    st.button(
        "🇪🇬 AR",
        key="side_ar",
        use_container_width=True,
        type="primary" if IS_AR else "secondary",
        on_click=switch_language,
        args=("ar",)
    )

with side_en:
    st.button(
        "🇬🇧 EN",
        key="side_en",
        use_container_width=True,
        type="primary" if not IS_AR else "secondary",
        on_click=switch_language,
        args=("en",)
    )

st.sidebar.divider()

st.sidebar.subheader(t["model_info"])

st.sidebar.metric(
    t["auc"],
    f"{val_auc:.4f}"
)

st.sidebar.metric(
    t["threshold"],
    f"{threshold:.2f}"
)


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    f'<div class="main-title">🏦 {t["title"]}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="main-subtitle">{t["subtitle"]}</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# RESULT DISPLAY
# =====================================================

def show_result(probability):

    risk = risk_level(probability, threshold)

    risk_translations = {
        "High": ("high", "high_message"),
        "Medium": ("medium", "medium_message"),
        "Low": ("low", "low_message")
    }

    risk_key, message_key = risk_translations[risk]

    c1, c2 = st.columns(2)

    c1.metric(
        t["probability"],
        f"{probability:.1%}"
    )

    c2.metric(
        t["risk"],
        t[risk_key]
    )

    st.progress(min(probability / 0.5, 1.0))

    if risk == "High":
        st.error(f"⚠️ {t[message_key]}")

    elif risk == "Medium":
        st.warning(f"⚡ {t[message_key]}")

    else:
        st.success(f"✅ {t[message_key]}")


# =====================================================
# TABS
# =====================================================

tab1, tab2 = st.tabs([
    t["single_tab"],
    t["csv_tab"]
])


# =====================================================
# SINGLE APPLICANT
# =====================================================

with tab1:

    st.markdown(
        f'<div class="section-title">{t["personal_info"]}</div>',
        unsafe_allow_html=True
    )

    with st.form("single"):

        a, b, c = st.columns(3)

        contract = a.selectbox(
            t["contract"],
            cats["NAME_CONTRACT_TYPE"]
        )

        gender = b.selectbox(
            t["gender"],
            cats["CODE_GENDER"]
        )

        income_type = c.selectbox(
            t["income_type"],
            cats["NAME_INCOME_TYPE"]
        )

        education = a.selectbox(
            t["education"],
            cats["NAME_EDUCATION_TYPE"]
        )

        family = b.selectbox(
            t["family"],
            cats["NAME_FAMILY_STATUS"]
        )

        housing = c.selectbox(
            t["housing"],
            cats["NAME_HOUSING_TYPE"]
        )

        occupation = a.selectbox(
            t["occupation"],
            cats["OCCUPATION_TYPE"]
        )

        organization = b.selectbox(
            t["organization"],
            cats["ORGANIZATION_TYPE"]
        )

        region = c.selectbox(
            t["region"],
            [1, 2, 3],
            index=1
        )

        age = a.number_input(
            t["age"], 18, 80, 40
        )

        income = b.number_input(
            t["income"],
            0.0, 10_000_000.0, 150_000.0, 10_000.0
        )

        credit = c.number_input(
            t["credit"],
            0.0, 10_000_000.0, 500_000.0, 10_000.0
        )

        annuity = a.number_input(
            t["annuity"],
            0.0, 500_000.0, 25_000.0, 1_000.0
        )

        goods = b.number_input(
            t["goods"],
            0.0, 10_000_000.0, 450_000.0, 10_000.0
        )

        children = c.number_input(
            t["children"], 0, 20, 0
        )

        fam_members = a.number_input(
            t["family_members"], 1, 20, 2
        )

        employed = b.number_input(
            t["employed"], 0.0, 60.0, 5.0, 0.5
        )

        no_job = c.checkbox(t["no_job"])

        has_car = a.checkbox(t["has_car"])

        car_age = b.number_input(
            t["car_age"], 0, 80, 5
        )

        work_phone = c.checkbox(t["work_phone"])

        st.markdown(f"### {t['ext_title']}")
        st.caption(t["ext_desc"])

        ext_columns = st.columns(3)
        ext = []

        for i, col in enumerate(ext_columns, start=1):

            known = col.checkbox(
                f"EXT_SOURCE_{i} {t['available']}",
                value=True,
                key=f"known_{i}"
            )

            value = col.slider(
                f"EXT_SOURCE_{i}",
                0.0, 1.0, 0.5, 0.01,
                key=f"ext_{i}"
            )

            ext.append(value if known else None)

        more = st.checkbox(t["extra"])

        with st.expander(t["extra_title"]):

            m1, m2, m3 = st.columns(3)

            reg_years = m1.number_input(
                t["registration"], 0.0, 80.0, 10.0
            )

            id_years = m2.number_input(
                t["id_publish"], 0.0, 80.0, 8.0
            )

            phone_years = m3.number_input(
                t["phone_change"], 0.0, 20.0, 2.0
            )

            bureau_year = m1.number_input(
                t["bureau"], 0, 30, 1
            )

        go = st.form_submit_button(
            t["calculate"],
            use_container_width=True
        )


    if go:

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
            "DAYS_EMPLOYED": (
                365243 if no_job else -employed * 365
            ),
            "FLAG_EMP_PHONE": 0 if no_job else 1,
            "FLAG_WORK_PHONE": int(work_phone),
            "OWN_CAR_AGE": car_age if has_car else None,
            "EXT_SOURCE_1": ext[0],
            "EXT_SOURCE_2": ext[1],
            "EXT_SOURCE_3": ext[2],
        }

        if more:

            payload.update({
                "DAYS_REGISTRATION": -reg_years * 365,
                "DAYS_ID_PUBLISH": -id_years * 365,
                "DAYS_LAST_PHONE_CHANGE": -phone_years * 365,
                "AMT_REQ_CREDIT_BUREAU_YEAR": bureau_year,
            })

        try:

            probability = predict(bundle, [payload])[0]

            show_result(probability)

        except Exception as e:

            st.error(f"{t['prediction_error']}: {e}")


# =====================================================
# CSV BATCH PREDICTION
# =====================================================

with tab2:

    st.write(t["csv_desc"])

    file = st.file_uploader(
        t["upload"],
        type=["csv"]
    )

    if file is not None:

        try:

            df = pd.read_csv(file)

            st.info(
                f"{t['customers']}: {len(df):,}"
            )

            st.subheader(t["preview"])

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            if st.button(
                t["predict_all"],
                use_container_width=True
            ):

                if df.empty:
                    st.warning(t["empty"])
                    st.stop()

                predictions = []

                progress = st.progress(0.0)

                chunk_size = 5000

                for i in range(0, len(df), chunk_size):

                    chunk = df.iloc[i:i + chunk_size]

                    probabilities = predict(
                        bundle,
                        chunk.to_dict(orient="records")
                    )

                    predictions.extend(probabilities)

                    progress.progress(
                        min((i + len(chunk)) / len(df), 1.0)
                    )

                results = pd.DataFrame({
                    "probability": predictions
                })

                results["risk"] = results["probability"].apply(
                    lambda p: risk_level(p, threshold)
                )

                results["risk"] = results["risk"].map({
                    "High": t["high"],
                    "Medium": t["medium"],
                    "Low": t["low"]
                })

                results = results.rename(columns={
                    "probability": t["probability"],
                    "risk": t["risk"]
                })

                if "SK_ID_CURR" in df.columns:

                    results.insert(
                        0,
                        "SK_ID_CURR",
                        df["SK_ID_CURR"].values
                    )

                st.success(t["success"])

                st.subheader(t["result_preview"])

                st.dataframe(
                    results.head(100),
                    use_container_width=True
                )

                st.subheader(t["distribution"])

                risk_counts = results[t["risk"]].value_counts()

                st.bar_chart(risk_counts)

                st.download_button(
                    label=t["download"],
                    data=results.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"{t['csv_error']}: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    f"🏦 {t['footer']}"
)
