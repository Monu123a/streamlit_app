import streamlit as st
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Logistic Regression - Breast Cancer Classification", layout="wide")

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
    }
    .prediction-card {
        padding: 20px;
        background-color: white;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("🩺 Breast Cancer Classification")
st.markdown("### Predicting Diagnosis: Malignant or Benign using Logistic Regression")
st.divider()

# Sidebar: Model Parameters
st.sidebar.header("⚙️ Model Configuration")
c_param = st.sidebar.slider("Regularization Strength (C)", 0.01, 10.0, 1.0, help="Lower values mean stronger regularization")
penalty = st.sidebar.selectbox("Penalty Type", ["l2", "none"], help="Regularization penalty (Logistic Regression uses L2 by default)")
test_size = st.sidebar.slider("Test Set Size (%)", 10, 50, 20) / 100

# Load & Prepare Data
@st.cache_data
def load_data():
    cancer = datasets.load_breast_cancer()
    df = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    return df, cancer.target_names

df, target_names = load_data()

# Model Training
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression Model
# Handle 'none' penalty for newer versions of sklearn
if penalty == "none":
    model = LogisticRegression(C=1.0, penalty=None, max_iter=10000)
else:
    model = LogisticRegression(C=c_param, penalty=penalty, max_iter=10000)

model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

# Layout: Main Sections
tab1, tab2, tab3 = st.tabs(["📊 Dataset Overview", "📈 Model Performance", "🔮 Interactive Prediction"])

with tab1:
    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Dataset statistics:**")
        st.write(df.describe())
    with col2:
        st.write("**Target Distribution:**")
        target_counts = df['target'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=[target_names[0], target_names[1]], y=target_counts, palette="viridis", ax=ax)
        ax.set_ylabel("Count")
        st.pyplot(fig)

with tab2:
    st.subheader("Model Evaluation")
    st.metric("Accuracy Score", f"{accuracy:.2%}")
    
    col_l, col_r = st.columns(2)
    with col_l:
        st.write("**Confusion Matrix:**")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    with col_r:
        st.write("**Classification Report:**")
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.table(report_df)

with tab3:
    st.subheader("Real-Time Prediction")
    st.write("Input the mean feature values below to get a prediction for the sample.")
    
    # We take the 5 most important features for simplicity in manual input
    # Based on coefficents of the model
    importance = np.abs(model.coef_[0])
    feature_indices = np.argsort(importance)[::-1][:10]
    top_features = X.columns[feature_indices]
    
    st.info(f"Using top 10 influential features (mean values) for prediction:")
    
    input_data = {}
    cols = st.columns(2)
    for i, feature in enumerate(top_features):
        with cols[i % 2]:
            input_data[feature] = st.number_input(f"{feature}", 
                                                 value=float(df[feature].mean()),
                                                 format="%.4f")
            
    # Prepare dummy input for remaining features to match model input shape
    full_input = {col: df[col].mean() for col in X.columns}
    full_input.update(input_data)
    input_df = pd.DataFrame([full_input])
    
    st.markdown("---")
    if st.button("🚀 Predict Diagnosis"):
        # Scale the full input
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0]
        
        predicted_name = target_names[prediction]
        confidence = prob[prediction]
        
        st.markdown(f"""
        <div class="prediction-card">
            <h4>Prediction Result: <span style='color: {"#e74c3c" if prediction == 0 else "#2ecc71"}'>{predicted_name.upper()}</span></h4>
            <p>Confidence: <b>{confidence:.2%}</b></p>
        </div>
        """, unsafe_allow_html=True)
        
        if prediction == 0:
            st.warning("⚠️ High risk detected. Please consult with a professional.")
        else:
            st.success("✅ Lower risk detected. Maintenance of health is recommended.")

st.divider()
st.caption("Developed by Antigravity AI | Project: Logistic Regression with Streamlit")
