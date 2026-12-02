
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #F4F7FB;
    color: #1E293B;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #14213D;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Header */

.main-header {
    background: linear-gradient(120deg, #14213D, #2563EB);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.main-header h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.main-header p {
    color: #DBEAFE;
    font-size: 16px;
    margin-bottom: 0;
}

/* Section headings */

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #14213D;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Metric cards */

.metric-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #14213D;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* Category cards */

.category-card {
    background: white;
    border-radius: 14px;
    padding: 20px;
    border: 1px solid #E2E8F0;
    min-height: 125px;
}

.category-card h3 {
    color: #14213D;
    font-size: 17px;
    margin-bottom: 8px;
}

.category-card p {
    color: #64748B;
    font-size: 14px;
}

/* Request box */

.stTextArea textarea {
    background-color: white !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    color: #14213D !important;
    font-size: 16px !important;
    padding: 15px !important;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #1D4ED8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #1E40AF;
    color: white;
    border: none;
}

/* Result panel */

.result-panel {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 14px;
    padding: 24px;
    margin-top: 20px;
}

.result-label {
    color: #1E40AF;
    font-size: 14px;
    font-weight: 700;
}

.result-value {
    color: #14213D;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

/* Information cards */

.info-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #1E40AF;
    margin-bottom: 8px;
}

.info-card p {
    color: #475569;
    font-size: 14px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 25px 0 10px 0;
}

/* Divider */

hr {
    border-color: #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# DATASET SETTINGS
# ==================================================

DATA_PATH = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


# ==================================================
# LOAD AND VALIDATE DATA
# ==================================================

@st.cache_data
def load_data(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Your CSV must contain request and category columns."
        )

    df = df[["request", "category"]].copy()

    if df.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values."
        )

    for column in ["request", "category"]:

        df[column] = df[column].astype(str).str.strip()

        if (df[column] == "").any():
            raise ValueError(
                "The dataset contains blank values."
            )

    if len(df) != 90:
        raise ValueError(
            f"Expected 90 requests but found {len(df)}."
        )

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            "Category counts must be 30 Technology, "
            "30 Billing, and 30 Account Access."
        )

    return df


# ==================================================
# TRAIN MODEL AND EVALUATE
# ==================================================

@st.cache_resource
def train_model(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    df = df[["request", "category"]].copy()

    df["request"] = df["request"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


# ==================================================
# LOAD DATASET
# ==================================================

if not DATA_PATH.exists():

    st.error(
        "⚠️ tickets.csv was not found. "
        "Place it in the same folder as app.py."
    )

    st.stop()

try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    df = load_data(csv_contents)

    model, accuracy, test_examples = train_model(
        csv_contents
    )

except Exception as error:

    st.error(
        f"Unable to load the dataset or train the model: {error}"
    )

    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 🎧 HelpDesk AI")

    st.markdown("---")

    st.markdown("### Navigation")

    st.markdown("""
    - 🏠 Dashboard
    - 🎫 Classify Request
    - 📊 Dataset Overview
    - ⚙️ How It Works
    """)

    st.markdown("---")

    st.markdown("### AI Model")

    st.success("Model trained successfully")

    st.markdown("""
    **Algorithm:** Logistic Regression

    **Text Processing:** TF-IDF

    **Training Data:** 80%

    **Testing Data:** 20%
    """)

    st.markdown("---")

    st.caption("Classroom AI Help Desk Prototype")


# ==================================================
# MAIN HEADER
# ==================================================

st.markdown("""
<div class="main-header">

    <h1>🎧 HelpDesk AI</h1>

    <p>
    Intelligent support ticket classification.
    Automatically organize support requests into
    Technology, Billing, and Account Access.
    </p>

</div>
""", unsafe_allow_html=True)


# ==================================================
# DASHBOARD METRICS
# ==================================================

st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Total Requests</div>
        <div class="metric-value">90</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Categories</div>
        <div class="metric-value">3</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Test Accuracy</div>
        <div class="metric-value">{accuracy:.1%}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Test Examples</div>
        <div class="metric-value">{test_examples}</div>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# CATEGORY OVERVIEW
# ==================================================

st.markdown(
    '<div class="section-title">📁 Support Categories</div>',
    unsafe_allow_html=True
)

cat1, cat2, cat3 = st.columns(3)

with cat1:

    st.markdown(f"""
    <div class="category-card">
        <h3>💻 Technology</h3>
        <p>Computer problems, crashes, slow devices.</p>
        <strong>{EXPECTED_COUNTS["Technology"]} Requests</strong>
    </div>
    """, unsafe_allow_html=True)

with cat2:

    st.markdown(f"""
    <div class="category-card">
        <h3>💳 Billing</h3>
        <p>Charges, invoices, payments, refunds.</p>
        <strong>{EXPECTED_COUNTS["Billing"]} Requests</strong>
    </div>
    """, unsafe_allow_html=True)

with cat3:

    st.markdown(f"""
    <div class="category-card">
        <h3>🔐 Account Access</h3>
        <p>Passwords, sign-in issues, account recovery.</p>
        <strong>{EXPECTED_COUNTS["Account Access"]} Requests</strong>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# REQUEST CLASSIFICATION
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🎫 Classify a Support Request</div>',
    unsafe_allow_html=True
)

st.write(
    "Describe the customer's problem below. "
    "The AI will identify the most appropriate support category."
)

user_request = st.text_area(
    "Support Request",
    height=150,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications..."
    ),
    label_visibility="visible"
)

classify_button = st.button(
    "🔍 Classify Request",
    type="primary",
    use_container_width=True
)

if classify_button:

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        category_details = {
            "Technology": {
                "icon": "💻",
                "description": "This request should be handled by the Technology Support Team.",
                "color": "#2563EB"
            },
            "Billing": {
                "icon": "💳",
                "description": "This request should be handled by the Billing Support Team.",
                "color": "#059669"
            },
            "Account Access": {
                "icon": "🔐",
                "description": "This request should be handled by the Account Access Support Team.",
                "color": "#7C3AED"
            }
        }

        details = category_details[prediction]

        st.markdown(f"""
        <div class="result-panel">

            <div class="result-label">
                AI CLASSIFICATION RESULT
            </div>

            <div class="result-value">
                {details["icon"]} {prediction}
            </div>

            <p style="color:#475569; margin-top:12px;">
                {details["description"]}
            </p>

        </div>
        """, unsafe_allow_html=True)


# ==================================================
# DATASET DETAILS
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">📈 Dataset Distribution</div>',
    unsafe_allow_html=True
)

distribution = (
    df["category"]
    .value_counts()
    .reindex(EXPECTED_COUNTS.keys(), fill_value=0)
)

st.bar_chart(distribution)

with st.expander("View dataset category counts"):

    st.dataframe(
        distribution.rename("Number of Requests"),
        use_container_width=True
    )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🧠 Model Performance</div>',
    unsafe_allow_html=True
)

st.markdown(f"""
<div class="info-card">

    <h4>Machine Learning Evaluation</h4>

    <p>
    The dataset is divided into 80% training data
    and 20% testing data using stratified sampling.
    </p>

    <p>
    <strong>Training examples:</strong> {len(df) - test_examples}
    </p>

    <p>
    <strong>Testing examples:</strong> {test_examples}
    </p>

    <p>
    <strong>Test accuracy:</strong> {accuracy:.1%}
    </p>

</div>
""", unsafe_allow_html=True)

st.info(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)


# ==================================================
# EXAMPLE REQUESTS
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">💡 Try These Example Requests</div>',
    unsafe_allow_html=True
)

example1, example2, example3 = st.columns(3)

with example1:

    st.markdown("""
    <div class="info-card">
        <h4>💻 Technology</h4>
        <p>
        My computer crashes whenever I open
        several applications.
        </p>
    </div>
    """, unsafe_allow_html=True)

with example2:

    st.markdown("""
    <div class="info-card">
        <h4>💳 Billing</h4>
        <p>
        I was charged twice for the same
        monthly subscription.
        </p>
    </div>
    """, unsafe_allow_html=True)

with example3:

    st.markdown("""
    <div class="info-card">
        <h4>🔐 Account Access</h4>
        <p>
        I forgot my password and cannot
        sign in to my account.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# HOW IT WORKS
# ==================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">⚙️ How It Works</div>',
    unsafe_allow_html=True
)

with st.expander("Step 1 - Load the Dataset"):

    st.write(
        "The application reads 90 fictional support "
        "requests from the existing tickets.csv file."
    )

with st.expander("Step 2 - Process the Text"):

    st.write(
        "TF-IDF converts words and phrases into numerical "
        "features that the machine learning model can process."
    )

with st.expander("Step 3 - Train the AI Model"):

    st.write(
        "Logistic Regression learns patterns from the "
        "training examples and their assigned categories."
    )

with st.expander("Step 4 - Classify New Requests"):

    st.write(
        "The trained model predicts whether a new support "
        "request belongs to Technology, Billing, or Account Access."
    )

with st.expander("Step 5 - Evaluate Model Performance"):

    st.write(
        "The app evaluates predictions against a separate "
        "20% testing dataset and calculates test accuracy."
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">

    <strong>HelpDesk AI</strong><br>

    Classroom prototype trained on fictional examples.
    Predictions may be incorrect.
    Unrelated requests may still receive a category.

    <br><br>

    User requests are processed locally and are not saved
    or sent to external services.

</div>
""", unsafe_allow_html=True)
