
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Placement Analytics",
    page_icon="🎓",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1020;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #151d35;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    color: #a5b4fc;
    font-size: 16px;
}

.metric-card {
    background: linear-gradient(135deg, #202c50, #343b75);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #475569;
}

.metric-label {
    color: #cbd5e1;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: bold;
}

.section-title {
    color: #c4b5fd;
    font-size: 24px;
    font-weight: bold;
}

.stButton button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    padding: 10px 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA AND MODEL ----------------

@st.cache_data
def load_data():
    return pd.read_csv("data/Placement_Data_Full_Class.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/placement_model.pkl")

df = load_data()
model = load_model()

# ---------------- SIDEBAR ----------------

st.sidebar.title("🎓 Placement Explorer")
st.sidebar.caption("Student Analytics Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Placement Analysis",
        "Predict Placement"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Machine Learning Project\n\n"
    "Student Placement Prediction & Analysis"
)

# ---------------- DASHBOARD OVERVIEW ----------------

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">Student Placement Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore student performance, placement trends and insights.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    total = len(df)
    placed = (df["status"] == "Placed").sum()
    not_placed = (df["status"] == "Not Placed").sum()
    rate = placed / total * 100

    model_accuracy = 86.05

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "TOTAL STUDENTS", total),
        (c2, "PLACED STUDENTS", placed),
        (c3, "NOT PLACED", not_placed),
        (c4, "PLACEMENT RATE", f"{rate:.1f}%")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.markdown(
        '<div class="section-title">Placement Insights</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        placement_counts = df["status"].value_counts().reset_index()
        placement_counts.columns = ["Status", "Students"]

        fig = px.pie(
            placement_counts,
            names="Status",
            values="Students",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Placed": "#22c55e",
                "Not Placed": "#f97316"
            },
            title="Placement Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.histogram(
            df,
            x="ssc_p",
            color="status",
            nbins=15,
            barmode="overlay",
            color_discrete_map={
                "Placed": "#22c55e",
                "Not Placed": "#f97316"
            },
            title="SSC Score Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Model accuracy: 86.05% on the original 43-student test set. "
        "This is the previously measured holdout accuracy, not a live evaluation."
    )

# ---------------- PLACEMENT ANALYSIS ----------------

elif page == "Placement Analysis":

    st.markdown(
        '<div class="main-title">Placement Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Discover which factors are associated with student placement.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df,
            x="status",
            y="degree_p",
            color="status",
            color_discrete_map={
                "Placed": "#22c55e",
                "Not Placed": "#f97316"
            },
            title="Degree Percentage vs Placement"
        )

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        work_data = pd.crosstab(
            df["workex"],
            df["status"]
        ).reset_index()

        work_data = work_data.melt(
            id_vars="workex",
            var_name="Status",
            value_name="Students"
        )

        fig = px.bar(
            work_data,
            x="workex",
            y="Students",
            color="Status",
            barmode="group",
            color_discrete_map={
                "Placed": "#22c55e",
                "Not Placed": "#f97316"
            },
            title="Work Experience and Placement"
        )

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Specialisation Analysis")

    spec_data = pd.crosstab(
        df["specialisation"],
        df["status"]
    ).reset_index()

    spec_data = spec_data.melt(
        id_vars="specialisation",
        var_name="Status",
        value_name="Students"
    )

    fig = px.bar(
        spec_data,
        x="specialisation",
        y="Students",
        color="Status",
        barmode="group",
        color_discrete_map={
            "Placed": "#22c55e",
            "Not Placed": "#f97316"
        },
        title="MBA Specialisation vs Placement"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "These charts show patterns in the dataset. "
        "They do not establish that a factor causes placement."
    )

# ---------------- PREDICT PLACEMENT ----------------

elif page == "Predict Placement":

    st.markdown(
        '<div class="main-title">AI Placement Predictor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter student details to estimate placement probability.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("student_form"):

        st.subheader("📚 Academic Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            ssc_p = st.number_input(
                "SSC Percentage",
                0.0, 100.0, 75.0
            )

        with c2:
            hsc_p = st.number_input(
                "HSC Percentage",
                0.0, 100.0, 70.0
            )

        with c3:
            degree_p = st.number_input(
                "Degree Percentage",
                0.0, 100.0, 70.0
            )

        c4, c5 = st.columns(2)

        with c4:
            etest_p = st.number_input(
                "Employability Test",
                0.0, 100.0, 75.0
            )

        with c5:
            mba_p = st.number_input(
                "MBA Percentage",
                0.0, 100.0, 65.0
            )

        st.divider()
        st.subheader("👤 Student Background")

        c1, c2 = st.columns(2)

        with c1:
            gender = st.selectbox("Gender", ["M", "F"])
            ssc_b = st.selectbox(
                "SSC Board",
                ["Central", "Others"]
            )
            hsc_b = st.selectbox(
                "HSC Board",
                ["Central", "Others"]
            )
            hsc_s = st.selectbox(
                "HSC Stream",
                ["Commerce", "Science", "Arts"]
            )

        with c2:
            degree_t = st.selectbox(
                "Degree Type",
                ["Sci&Tech", "Comm&Mgmt", "Others"]
            )
            workex = st.selectbox(
                "Work Experience",
                ["Yes", "No"]
            )
            specialisation = st.selectbox(
                "MBA Specialisation",
                ["Mkt&Fin", "Mkt&HR"]
            )

        predict_button = st.form_submit_button(
            "🚀 Predict Placement",
            use_container_width=True
        )

    if predict_button:

        student = pd.DataFrame([{
            "gender": gender,
            "ssc_p": ssc_p,
            "ssc_b": ssc_b,
            "hsc_p": hsc_p,
            "hsc_b": hsc_b,
            "hsc_s": hsc_s,
            "degree_p": degree_p,
            "degree_t": degree_t,
            "workex": workex,
            "etest_p": etest_p,
            "specialisation": specialisation,
            "mba_p": mba_p
        }])

        prediction = model.predict(student)[0]
        probabilities = model.predict_proba(student)[0]
        classes = list(model.classes_)

        placed_prob = probabilities[classes.index(1)] * 100
        not_placed_prob = probabilities[classes.index(0)] * 100

        st.divider()
        st.subheader("✨ Prediction Results")

        if prediction == 1:
            st.success("Student is predicted to be PLACED!")
        else:
            st.warning("Student is predicted to be NOT PLACED.")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Placement Probability",
                f"{placed_prob:.2f}%"
            )

        with c2:
            st.metric(
                "Not Placed Probability",
                f"{not_placed_prob:.2f}%"
            )

        result_data = pd.DataFrame({
            "Outcome": ["Placed", "Not Placed"],
            "Probability": [placed_prob, not_placed_prob]
        })

        fig = px.bar(
            result_data,
            x="Outcome",
            y="Probability",
            color="Outcome",
            text_auto=".1f",
            color_discrete_map={
                "Placed": "#22c55e",
                "Not Placed": "#f97316"
            },
            title="Student Placement Probability"
        )

        fig.update_layout(
            template="plotly_dark",
            yaxis_range=[0, 100]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Prediction is an estimate from the trained model, "
            "not a guarantee of employment."
        )
