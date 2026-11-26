
import pandas as pd
import streamlit as st

from predictor import load_bundle, predict, risk_level

st.set_page_config(
    page_title="Home Credit Risk",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 تقييم مخاطر التعثر في السداد")


# Load model directly
@st.cache_resource
def get_bundle():
    return load_bundle("model.joblib")


try:
    bundle = get_bundle()
    cats = bundle["categories"]
    threshold = bundle["threshold"]
    val_auc = bundle["val_auc"]

except Exception as e:
    st.error(f"حدث خطأ أثناء تحميل الموديل: {e}")
    st.stop()


st.sidebar.caption(
    f"Validation ROC-AUC: {val_auc} | High-risk threshold: {threshold}"
)


def show_result(res):
    p = res["probability"]

    c1, c2 = st.columns(2)
    c1.metric("احتمال التعثر", f"{p:.1%}")
    c2.metric("مستوى الخطورة", res["risk"])

    st.progress(min(p / 0.5, 1.0))

    {
        "High": st.error,
        "Medium": st.warning,
        "Low": st.success
    }[res["risk"]](f"مستوى الخطورة: {res['risk']}")


tab1, tab2 = st.tabs(["عميل واحد", "ملف CSV"])


# -----------------------------------------
# Single applicant prediction
# -----------------------------------------

with tab1:

    with st.form("single"):

        a, b, c = st.columns(3)

        contract = a.selectbox(
            "NAME_CONTRACT_TYPE",
            cats["NAME_CONTRACT_TYPE"]
        )

        gender = b.selectbox(
            "CODE_GENDER",
            cats["CODE_GENDER"]
        )

        income_type = c.selectbox(
            "NAME_INCOME_TYPE",
            cats["NAME_INCOME_TYPE"]
        )

        education = a.selectbox(
            "NAME_EDUCATION_TYPE",
            cats["NAME_EDUCATION_TYPE"]
        )

        family = b.selectbox(
            "NAME_FAMILY_STATUS",
            cats["NAME_FAMILY_STATUS"]
        )

        housing = c.selectbox(
            "NAME_HOUSING_TYPE",
            cats["NAME_HOUSING_TYPE"]
        )

        occupation = a.selectbox(
            "OCCUPATION_TYPE",
            cats["OCCUPATION_TYPE"]
        )

        organization = b.selectbox(
            "ORGANIZATION_TYPE",
            cats["ORGANIZATION_TYPE"]
        )

        region = c.selectbox(
            "REGION_RATING_CLIENT",
            [1, 2, 3],
            index=1
        )

        age = a.number_input(
            "Age (years)", 18, 80, 40
        )

        income = b.number_input(
            "AMT_INCOME_TOTAL",
            0.0, 10_000_000.0, 150_000.0, 10_000.0
        )

        credit = c.number_input(
            "AMT_CREDIT",
            0.0, 10_000_000.0, 500_000.0, 10_000.0
        )

        annuity = a.number_input(
            "AMT_ANNUITY",
            0.0, 500_000.0, 25_000.0, 1_000.0
        )

        goods = b.number_input(
            "AMT_GOODS_PRICE",
            0.0, 10_000_000.0, 450_000.0, 10_000.0
        )

        children = c.number_input(
            "CNT_CHILDREN", 0, 20, 0
        )

        fam_members = a.number_input(
            "CNT_FAM_MEMBERS", 1, 20, 2
        )

        employed = b.number_input(
            "Years employed", 0.0, 60.0, 5.0, 0.5
        )

        no_job = c.checkbox(
            "مفيش شغل / معاش (no employment record)"
        )

        has_car = a.checkbox("عنده عربية")

        car_age = b.number_input(
            "Car age (years)", 0, 80, 5
        )

        work_phone = c.checkbox("عنده تليفون شغل")

        st.markdown(
            "**EXT_SOURCE scores** — تقييمات خارجية للعميل"
        )

        st.caption(
            "لو التقييم غير متاح، ألغِ تحديد خانة متاح."
        )

        e = st.columns(3)
        ext = []

        for i, col in enumerate(e, start=1):

            known = col.checkbox(
                f"EXT_SOURCE_{i} متاح",
                value=True,
                key=f"k{i}"
            )

            val = col.slider(
                f"EXT_SOURCE_{i}",
                0.0, 1.0, 0.5, 0.01,
                key=f"v{i}"
            )

            ext.append(val if known else None)

        more = st.checkbox("إدخال تفاصيل إضافية (اختياري)")

        with st.expander("تفاصيل إضافية"):

            m1, m2, m3 = st.columns(3)

            reg_years = m1.number_input(
                "Years since registration", 0.0, 80.0, 10.0
            )

            id_years = m2.number_input(
                "Years since ID published", 0.0, 80.0, 8.0
            )

            phone_years = m3.number_input(
                "Years since phone change", 0.0, 20.0, 2.0
            )

            bureau_year = m1.number_input(
                "Credit bureau requests (last year)", 0, 30, 1
            )

        go = st.form_submit_button("احسب")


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

            result = {
                "probability": probability,
                "risk": risk_level(probability, threshold)
            }

            show_result(result)

        except Exception as e:
            st.error(f"حدث خطأ أثناء التنبؤ: {e}")


# -----------------------------------------
# CSV batch prediction
# -----------------------------------------

with tab2:

    st.write(
        "ارفع ملف CSV بنفس أعمدة test.csv "
        "(وجود SK_ID_CURR اختياري)."
    )

    file = st.file_uploader("CSV", type="csv")

    if file is not None:

        try:
            df = pd.read_csv(file)

            st.write(f"عدد العملاء: {len(df)}")
            st.dataframe(df.head())

            if st.button("توقّع للكل"):

                if len(df) == 0:
                    st.warning("الملف فارغ.")
                    st.stop()

                predictions = []
                bar = st.progress(0.0)

                chunk_size = 5000

                for i in range(0, len(df), chunk_size):

                    chunk = df.iloc[i:i + chunk_size]

                    probabilities = predict(
                        bundle,
                        chunk.to_dict(orient="records")
                    )

                    predictions.extend(probabilities)

                    bar.progress(
                        min((i + len(chunk)) / len(df), 1.0)
                    )

                results = pd.DataFrame({
                    "probability": predictions
                })

                results["risk"] = results["probability"].apply(
                    lambda p: risk_level(p, threshold)
                )

                if "SK_ID_CURR" in df.columns:
                    results.insert(
                        0,
                        "SK_ID_CURR",
                        df["SK_ID_CURR"].values
                    )

                st.success("تم التنبؤ لجميع العملاء بنجاح!")

                st.dataframe(results.head(100))

                st.subheader("توزيع مستويات الخطورة")
                st.bar_chart(results["risk"].value_counts())

                st.download_button(
                    "حمّل النتائج",
                    results.to_csv(index=False),
                    "predictions.csv",
                    "text/csv"
                )

        except Exception as e:
            st.error(f"حدث خطأ أثناء معالجة الملف: {e}")
