import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title='Loan Approval Predictor', layout='wide')
st.title('Loan Approval Prediction App')
st.write('Enter loan applicant details and get an immediate approval prediction.')

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv('loan.csv')
    return df

@st.cache_resource(show_spinner=False)
def build_model():
    df = load_data()
    X = df.drop(columns=['Loan Approved'])
    y = df['Loan Approved'].values

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ('num', StandardScaler(), num_cols)
    ])

    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=2000, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    return pipeline, accuracy


def predict_loan(_pipeline, applicant_dict):
    applicant_df = pd.DataFrame([applicant_dict])
    pred = _pipeline.predict(applicant_df)[0]
    prob = float(_pipeline.predict_proba(applicant_df)[0][1])
    return int(pred), prob


# Load dataset and build model
try:
    data = load_data()
except FileNotFoundError:
    st.error('loan.csv not found in the workspace directory. Place loan.csv in the same folder as this app.')
    st.stop()

pipeline, accuracy = build_model()

st.subheader('Model Accuracy Score')
st.write(f'- **Logistic Regression**: {accuracy:.4f}')

with st.sidebar:
    st.header('Applicant Information')
    gender = st.selectbox('Gender', options=sorted(data['Gender'].dropna().unique()))
    married = st.selectbox('Married', options=sorted(data['Married'].dropna().unique()))
    dependents = st.selectbox('Dependents', options=sorted(data['Dependents'].dropna().unique(), key=lambda x: (x == '3+', x)))
    education = st.selectbox('Education', options=sorted(data['Education'].dropna().unique()))
    self_employed = st.selectbox('Self Employed', options=sorted(data['Self Employed'].dropna().unique()))
    property_area = st.selectbox('Property Area', options=sorted(data['Property Area'].dropna().unique()))
    home_ownership = st.selectbox('Home Ownership', options=sorted(data['Home Ownership'].dropna().unique()))
    loan_purpose = st.selectbox('Loan Purpose', options=sorted(data['Loan Purpose'].dropna().unique()))
    age = st.number_input('Age', min_value=18, max_value=100, value=30)
    applicant_income = st.number_input('Applicant Income ($)', min_value=0, max_value=1000000, value=5000, step=100)
    coapplicant_income = st.number_input('Coapplicant Income ($)', min_value=0, max_value=1000000, value=0, step=100)
    loan_amount = st.number_input('Loan Amount ($000)', min_value=1, max_value=1000, value=100, step=1)
    loan_term = st.number_input('Loan Term (months)', min_value=1, max_value=480, value=360, step=12)
    credit_history = st.selectbox('Credit History', options=sorted(data['Credit History'].dropna().unique()))
    credit_score = st.number_input('Credit Score', min_value=300, max_value=900, value=650, step=1)
    employment_years = st.number_input('Employment Years', min_value=0, max_value=50, value=5, step=1)
    existing_loans = st.number_input('Existing Loans', min_value=0, max_value=10, value=0, step=1)

    applicant_data = {
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self Employed': self_employed,
        'Property Area': property_area,
        'Home Ownership': home_ownership,
        'Loan Purpose': loan_purpose,
        'Age': age,
        'Applicant Income($)': applicant_income,
        'Coapplicant Income($)': coapplicant_income,
        'Loan Amount($000)': loan_amount,
        'Loan Term(months)': loan_term,
        'Credit History': credit_history,
        'Credit Score': credit_score,
        'Employment Years': employment_years,
        'Existing Loans': existing_loans
    }

st.subheader('Instant Approval Prediction')
if st.button('Predict Loan Approval'):
    prediction, probability = predict_loan(pipeline, applicant_data)
    status = 'Approved' if prediction == 1 else 'Denied'
    st.metric('Loan Decision', status)
    st.write(f'Approval probability: **{probability:.2%}**')
    st.write('This prediction is generated immediately for the provided input, without manual approval steps.')
else:
    st.info('Provide applicant details in the sidebar and click Predict Loan Approval to get an instant result.')
