import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix, classification_report

# =========================================================
# AURUM | EMPLOYEE ATTRITION + CROSS VALIDATION
# Optimized: one cached CV run + cached final model
# =========================================================
st.set_page_config(
    page_title="AURUM | Attrition Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: radial-gradient(circle at 85% 0%, #3B2C13 0%, #19150E 38%, #100F0C 100%);
    color: #F7F0DF;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { color: #F5D991 !important; }
p, label, span { }
[data-testid="stSidebar"] {
    background: #17130D;
    border-right: 1px solid #765925;
}
.hero {
    padding: 30px 32px;
    border: 1px solid #A27A32;
    border-radius: 24px;
    background: linear-gradient(115deg, rgba(214,168,79,.24), rgba(35,27,15,.94));
    box-shadow: 0 16px 40px rgba(0,0,0,.28);
    margin-bottom: 22px;
}
.kicker {
    color:#D6A84F;
    letter-spacing:3px;
    font-size:11px;
    font-weight:700;
}
.hero-title {
    font-family:'Playfair Display',serif;
    font-size:clamp(30px, 4vw, 46px);
    color:#F8E8BC;
    margin:5px 0;
}
.hero-sub { color:#C8B994; font-size:14px; }
.metric-card {
    background: linear-gradient(145deg,#342817,#211A10);
    border:1px solid #80602D;
    border-radius:17px;
    padding:17px 19px;
    min-height:118px;
}
.metric-label {
    color:#C7B48D;
    font-size:11px;
    letter-spacing:1.4px;
    font-weight:700;
}
.metric-value {
    color:#F1D18A;
    font-size:29px;
    font-weight:700;
    margin-top:8px;
}
.metric-note { color:#A99B7E; font-size:11px; margin-top:5px; }
.panel {
    background:linear-gradient(145deg, rgba(55,43,24,.96), rgba(31,25,16,.98));
    border:1px solid #80602D;
    border-radius:18px;
    padding:22px;
    margin:8px 0 16px 0;
    min-height:250px;
}
.panel-title {
    color:#F4D58A;
    font-size:18px;
    font-weight:700;
    margin-bottom:14px;
}
.profile-row {
    display:flex;
    justify-content:space-between;
    gap:14px;
    padding:9px 0;
    border-bottom:1px solid rgba(214,168,79,.18);
    color:#D8C9A8;
    font-size:14px;
}
.profile-row:last-child { border-bottom:0; }
.profile-value { color:#F4D58A; font-weight:700; text-align:right; }
div[data-testid="stTabs"] button { color:#CBB98F; }
div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#F4D58A;
    border-bottom-color:#D6A84F;
}
.stButton>button, .stDownloadButton>button {
    background:linear-gradient(100deg,#B88732,#E8C36F);
    color:#17120A;
    border:0;
    border-radius:10px;
    font-weight:700;
    min-height:43px;
}
.stButton>button:hover, .stDownloadButton>button:hover {
    background:#F4D58A;
    color:#17120A;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background:#292318;
    border-color:#80602D;
}
[data-testid="stDataFrame"] {
    border:1px solid #68502A;
    border-radius:12px;
}
[data-testid="stMetric"] {
    background:linear-gradient(145deg,#342817,#211A10);
    border:1px solid #80602D;
    border-radius:15px;
    padding:13px 16px;
}
[data-testid="stMetricLabel"] { color:#C7B48D !important; }
[data-testid="stMetricValue"] { color:#F1D18A !important; }
hr { border-color:#5D4826; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ----------------------- DATA -----------------------------
@st.cache_data(show_spinner=False)
def prepare_data(csv_bytes):
    df = pd.read_csv(io.BytesIO(csv_bytes))
    required = [
        "age", "years_at_company", "monthly_income", "overtime",
        "job_satisfaction", "department", "distance_km", "left_company"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV mein required columns missing hain: {missing}")

    df = df[required].copy()
    original_rows = len(df)
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Numeric columns ko safely numeric banana
    for col in ["age", "years_at_company", "monthly_income", "distance_km"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Notebook ke satisfaction mapping ke according
    df["job_satisfaction"] = df["job_satisfaction"].replace({
        "Low": "1", "Medium": "2", "High": "3", "Very High": "4"
    })
    df["job_satisfaction"] = pd.to_numeric(df["job_satisfaction"], errors="coerce")

    df["age"] = df["age"].fillna(df["age"].median())
    invalid_experience = df["years_at_company"] > (df["age"] - 18)
    df.loc[invalid_experience, "years_at_company"] = np.nan
    df["years_at_company"] = df["years_at_company"].fillna(
        df["years_at_company"].median()
    )

    df["department"] = (
        df["department"].astype(str).str.strip().str.upper()
        .str.replace(".", "", regex=False)
    )
    df["department"] = df["department"].replace({
        "SALES": "Sales", "HR": "HR", "IT": "IT"
    })

    df["overtime"] = df["overtime"].astype(str).str.strip().str.capitalize()
    df["overtime"] = df["overtime"].replace({"Y": "Yes", "N": "No"})
    df["left_company"] = df["left_company"].astype(str).str.strip().str.capitalize()

    df["overtime"] = df["overtime"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["left_company", "overtime", "job_satisfaction"]).copy()

    df = pd.get_dummies(df, columns=["department"], dtype=int)

    expected = [
        "age", "years_at_company", "monthly_income", "overtime",
        "job_satisfaction", "distance_km",
        "department_HR", "department_IT", "department_Sales"
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = 0

    X = df[expected].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).astype(float)
    y = df["left_company"].astype(str)

    return df, X, y, original_rows, duplicate_count


# ------------------- CACHED MODEL WORK --------------------
@st.cache_resource(show_spinner=False)
def run_model_analysis(X, y):
    """5-fold CV ek hi baar run hota hai; reruns par cached result milta hai."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = RandomForestClassifier(random_state=42, n_estimators=100)

    # Ek hi CV operation mein train/test scores aur fold estimators
    details = cross_validate(
        model,
        X,
        y,
        cv=folds,
        scoring="accuracy",
        return_train_score=True,
        return_estimator=True,
        n_jobs=1
    )

    # Har fold ke held-out records ki prediction se out-of-fold predictions
    cv_pred = np.empty(len(y), dtype=object)
    for (train_index, test_index), estimator in zip(folds.split(X, y), details["estimator"]):
        cv_pred[test_index] = estimator.predict(X.iloc[test_index])

    # Final model: poore dataset par sirf ek baar train
    final_model = RandomForestClassifier(random_state=42, n_estimators=100)
    final_model.fit(X, y)

    return details, cv_pred, final_model


# ----------------------- SIDEBAR --------------------------
st.sidebar.markdown("# ✦ AURUM")
st.sidebar.caption("PEOPLE ANALYTICS • MODEL VALIDATION")
uploaded = st.sidebar.file_uploader("Upload employee_attrition.csv", type=["csv"])
st.sidebar.markdown("---")
st.sidebar.markdown("**PROJECT WORKFLOW**")
st.sidebar.caption("Data cleaning → Random Forest → 5-Fold Cross Validation → Evaluation → Prediction")
st.sidebar.markdown("---")
st.sidebar.caption("Algorithm: RandomForestClassifier")
st.sidebar.caption("Validation: StratifiedKFold (5 folds)")
st.sidebar.caption("Random state: 42")

# ----------------------- LOAD DATA ------------------------
try:
    if uploaded is not None:
        csv_bytes = uploaded.getvalue()
    else:
        with open("employee_attrition.csv", "rb") as f:
            csv_bytes = f.read()

    df, X, y, original_rows, duplicate_count = prepare_data(csv_bytes)

except FileNotFoundError:
    st.error("employee_attrition.csv ko app.py ke same folder mein rakho ya sidebar se CSV upload karo.")
    st.stop()
except Exception as e:
    st.error(f"Data load karte waqt problem aayi: {e}")
    st.stop()

if y.nunique() != 2:
    st.error("Target column left_company mein exactly 2 classes (No aur Yes) honi chahiye.")
    st.stop()
if y.value_counts().min() < 5:
    st.error("5-fold Stratified Cross Validation ke liye har class mein minimum 5 records chahiye.")
    st.stop()

with st.spinner("Model aur 5-fold validation pehli baar run ho rahe hain..."):
    try:
        cv_details, cv_pred, final_model = run_model_analysis(X, y)
    except Exception as e:
        st.error(f"Model training mein problem aayi: {e}")
        st.stop()

scores = cv_details["test_score"]
train_scores = cv_details["train_score"]
avg_accuracy = float(scores.mean() * 100)

# ----------------------- HEADER ---------------------------
st.markdown("""
<div class="hero">
  <div class="kicker">WORKFORCE INTELLIGENCE • MODEL VALIDATION SUITE</div>
  <div class="hero-title">AURUM <span style="color:#D6A84F">Attrition</span> Studio</div>
  <div class="hero-sub">A golden dashboard to understand employee turnover and test model consistency across five different folds.</div>
</div>
""", unsafe_allow_html=True)

total = len(df)
left_count = int((y == "Yes").sum())
stay_count = int((y == "No").sum())
attrition = left_count / total * 100 if total else 0

# Four proper cards: all content is kept inside one HTML block per card
cols = st.columns(4)
metrics = [
    ("EMPLOYEE RECORDS", f"{total}", f"{duplicate_count} duplicate rows removed"),
    ("LEFT COMPANY", f"{left_count}", "Target: Yes"),
    ("ATTRITION RATE", f"{attrition:.1f}%", "Employees who left"),
    ("5-FOLD MEAN ACCURACY", f"{avg_accuracy:.1f}%", "Average validation accuracy")
]
for col, (label, value, note) in zip(cols, metrics):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.write("")
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "✦ Workforce Snapshot",
    "⌁ Cross Validation Lab",
    "◈ Model Evaluation",
    "✧ Employee Risk Test",
    "▤ Data Explorer"
])

# ------------------- TAB 1: OVERVIEW ----------------------
with tab1:
    st.markdown('<div class="kicker">01 / WORKFORCE SNAPSHOT</div>', unsafe_allow_html=True)
    a, b = st.columns([1, 1.25])

    with a:
        st.subheader("Employee status")
        fig = go.Figure(data=[go.Pie(
            labels=["Stayed", "Left"],
            values=[stay_count, left_count],
            hole=.72,
            marker=dict(colors=["#D6A84F", "#76501F"]),
            textinfo="label+percent"
        )])
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#F4E7C8",
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10),
            annotations=[dict(
                text=f"{total}<br><sup>employees</sup>",
                x=.5, y=.5, showarrow=False,
                font=dict(size=19, color="#F4D58A")
            )]
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        st.subheader("Attrition by department")
        dept_data = df.copy()
        dept_cols = [c for c in dept_data.columns if c.startswith("department_")]
        if dept_cols:
            dept_data["Department"] = (
                dept_data[dept_cols].idxmax(axis=1)
                .str.replace("department_", "", regex=False)
            )
            dept_summary = dept_data.groupby(
                ["Department", "left_company"]
            ).size().reset_index(name="Employees")
            fig2 = px.bar(
                dept_summary,
                x="Department",
                y="Employees",
                color="left_company",
                barmode="group",
                color_discrete_map={"No": "#D6A84F", "Yes": "#8C5E25"}
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E9DDBF",
                legend_title_text="Left company",
                margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Department information available nahi hai.")

    st.markdown("### Workforce summary")
    s1, s2, s3 = st.columns(3)
    s1.metric("Stayed", stay_count)
    s2.metric("Left", left_count)
    s3.metric("Attrition rate", f"{attrition:.1f}%")

# ---------------- TAB 2: CROSS VALIDATION ----------------
with tab2:
    st.markdown('<div class="kicker">02 / THE MAIN EXPERIMENT</div>', unsafe_allow_html=True)
    st.subheader("5-Fold Cross Validation")
    st.write(
        "Dataset ko 5 folds mein baanta gaya hai. Har round mein 4 folds training "
        "aur 1 fold validation ke liye use hota hai. Is tarah model 5 baar train aur validate hota hai."
    )

    fold_df = pd.DataFrame({
        "Fold": [f"Fold {i}" for i in range(1, 6)],
        "Accuracy (%)": (scores * 100).round(2)
    })
    st.dataframe(fold_df, use_container_width=True, hide_index=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=fold_df["Fold"],
        y=fold_df["Accuracy (%)"],
        marker_color=["#9B702E", "#B88732", "#D6A84F", "#E8C36F", "#F4D58A"],
        text=fold_df["Accuracy (%)"].astype(str) + "%",
        textposition="outside"
    ))
    fig.add_hline(
        y=avg_accuracy,
        line_dash="dash",
        line_color="#FFF0C2",
        annotation_text=f"Mean {avg_accuracy:.2f}%"
    )
    fig.update_layout(
        title="Accuracy across the five folds",
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 110],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F0E2C2",
        margin=dict(l=10, r=10, t=55, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean accuracy", f"{scores.mean():.3f}")
    m2.metric("Standard deviation", f"{scores.std():.3f}")
    m3.metric("Fold range", f"{scores.min():.3f} – {scores.max():.3f}")

    st.markdown("#### Training score vs validation score")
    score_compare = pd.DataFrame({
        "Fold": [f"Fold {i}" for i in range(1, 6)],
        "Training": train_scores,
        "Validation": scores
    }).melt("Fold", var_name="Score type", value_name="Accuracy")
    fig_compare = px.line(
        score_compare,
        x="Fold",
        y="Accuracy",
        color="Score type",
        markers=True,
        color_discrete_map={"Training": "#F4D58A", "Validation": "#A8752D"}
    )
    fig_compare.update_layout(
        yaxis_range=[0, 1.05],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F0E2C2",
        margin=dict(l=10, r=10, t=20, b=10)
    )
    st.plotly_chart(fig_compare, use_container_width=True)
    st.caption("Training aur validation scores ka gap model ke overfitting ko samajhne mein help karta hai.")

# ---------------- TAB 3: EVALUATION ----------------------
with tab3:
    st.markdown('<div class="kicker">03 / OUT-OF-FOLD EVALUATION</div>', unsafe_allow_html=True)
    st.write(
        "Confusion matrix aur classification report out-of-fold predictions par based hain. "
        "Har employee ki prediction us fold ke model se aati hai jisne us employee ko training mein nahi dekha."
    )
    cm = confusion_matrix(y, cv_pred, labels=["No", "Yes"])
    cm_fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Predicted No", "Predicted Yes"],
        y=["Actual No", "Actual Yes"],
        colorscale=[[0, "#211A10"], [0.5, "#8C6429"], [1, "#F0CE7D"]],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20}
    ))
    cm_fig.update_layout(
        title="Cross-validation confusion matrix",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F4E7C8",
        margin=dict(l=10, r=10, t=50, b=10)
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    report = classification_report(y, cv_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose().round(3)
    st.subheader("Classification report")
    st.dataframe(report_df, use_container_width=True)

    st.markdown("#### Notebook reference")
    st.caption(
        "Notebook ke saved run mein 5-fold scores [0.750, 0.812, 0.854, 0.792, 0.792] "
        "aur mean accuracy 0.800 thi. App current CSV par scores dobara calculate karta hai."
    )

# ---------------- TAB 4: EMPLOYEE PREDICTION -------------
with tab4:
    st.markdown('<div class="kicker">04 / INTERACTIVE EMPLOYEE PROFILE</div>', unsafe_allow_html=True)
    st.subheader("Employee risk test")
    st.write("Employee ki details enter karo. Right side par live profile preview dikhega.")

    left, right = st.columns([1, 1], gap="large")

    with left:
        age = st.slider("Age", 18, 65, 27, key="emp_age")
        max_experience = max(0, min(40, age - 18))
        experience = st.slider(
            "Years at company",
            min_value=0,
            max_value=max_experience,
            value=min(2, max_experience),
            key="emp_experience"
        )
        income = st.number_input(
            "Monthly income (₹)",
            min_value=0,
            max_value=500000,
            value=28000,
            step=1000,
            key="emp_income"
        )
        overtime = st.selectbox("Overtime", ["No", "Yes"], key="emp_overtime")
        satisfaction = st.select_slider(
            "Job satisfaction",
            options=[1, 2, 3, 4],
            value=2,
            key="emp_satisfaction"
        )
        department = st.selectbox("Department", ["HR", "IT", "Sales"], key="emp_department")
        distance = st.slider("Distance from home (km)", 1, 50, 25, key="emp_distance")

    with right:
        # One complete HTML block prevents the empty/open panel issue.
        st.markdown(
            f"""
            <div class="panel">
                <div class="kicker">LIVE PROFILE</div>
                <div class="panel-title">Employee profile preview</div>
                <div class="profile-row"><span>Age</span><span class="profile-value">{age} years</span></div>
                <div class="profile-row"><span>Experience</span><span class="profile-value">{experience} years</span></div>
                <div class="profile-row"><span>Monthly income</span><span class="profile-value">₹{income:,.0f}</span></div>
                <div class="profile-row"><span>Overtime</span><span class="profile-value">{overtime}</span></div>
                <div class="profile-row"><span>Job satisfaction</span><span class="profile-value">{satisfaction} / 4</span></div>
                <div class="profile-row"><span>Department</span><span class="profile-value">{department}</span></div>
                <div class="profile-row"><span>Distance from home</span><span class="profile-value">{distance} km</span></div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("✦ ANALYSE ATTRITION RISK", use_container_width=True, key="analyse_employee"):
        new_employee = pd.DataFrame([{
            "age": age,
            "years_at_company": experience,
            "monthly_income": income,
            "overtime": 1 if overtime == "Yes" else 0,
            "job_satisfaction": satisfaction,
            "distance_km": distance,
            "department_HR": 1 if department == "HR" else 0,
            "department_IT": 1 if department == "IT" else 0,
            "department_Sales": 1 if department == "Sales" else 0
        }])[X.columns]

        prediction = final_model.predict(new_employee)[0]
        probabilities = final_model.predict_proba(new_employee)[0]
        classes = list(final_model.classes_)
        yes_probability = float(probabilities[classes.index("Yes")]) * 100

        st.markdown("---")
        st.subheader("Prediction result")
        result_col, score_col = st.columns([1, 1])

        with result_col:
            if prediction == "Yes":
                st.warning("Model prediction: Employee may leave")
            else:
                st.success("Model prediction: Employee may stay")
            st.metric("Estimated probability of leaving", f"{yes_probability:.1f}%")

        with score_col:
            st.markdown("**Attrition probability meter**")
            st.progress(int(round(yes_probability)))
            st.caption(f"{yes_probability:.1f}% estimated probability of leaving")

        st.info(
            "Yeh machine-learning model ka estimate hai, kisi employee ke future ka certain result nahi."
        )

# ---------------- TAB 5: DATA EXPLORER -------------------
with tab5:
    st.markdown('<div class="kicker">05 / DATA QUALITY & FEATURES</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    d1.metric("Original rows", original_rows)
    d2.metric("Duplicate rows", duplicate_count)
    d3.metric("Rows after cleaning", len(df))

    st.subheader("Prepared feature matrix (X)")
    st.dataframe(X.head(15), use_container_width=True)

    st.subheader("Target distribution (y)")
    target_counts = y.value_counts().rename_axis("left_company").reset_index(name="count")
    st.dataframe(target_counts, use_container_width=True, hide_index=True)

    st.subheader("Cleaned dataset")
    st.dataframe(df.head(30), use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned CSV",
        csv,
        "employee_attrition_cleaned.csv",
        "text/csv"
    )

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#A99B7E;font-size:11px;letter-spacing:1px;">'
    'AURUM ATTRITION STUDIO • RANDOM FOREST • STRATIFIED 5-FOLD CROSS VALIDATION'
    '</div>',
    unsafe_allow_html=True
)
