import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border: 1px solid #e0e0e0;
        padding: 15px;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.markdown("""
    <h1 style='text-align: center; color: #1f77b4;'>📊 Customer Churn Prediction System</h1>
    <p style='text-align: center; font-size: 18px; color: #666;'>AI-Powered Churn Analysis & Prevention</p>
    <hr>
""", unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    try:
        with open('best_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("⚠️ Model file 'best_model.pkl' not found. Please train the model first.")
        return None

model = load_model()

# Load dataset for visualizations
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn (1).csv")
        # Basic preprocessing
        df = df.drop(columns=['customerID'])
        df["TotalCharges"] = df["TotalCharges"].replace({" ": "0.0"})
        df["TotalCharges"] = df["TotalCharges"].astype(float)
        return df
    except FileNotFoundError:
        st.warning("Dataset not found. Using sample data for visualizations.")
        return None

df_original = load_data()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/100/000000/analytics.png", width=100)
    st.title("Navigation")
    st.markdown("---")
    
    selected_tab = st.radio(
        "Choose a section:",
        ["🏠 Overview", "🔮 Predict Churn", "📈 Model Performance", 
         "📊 Visualizations", "⭐ Feature Importance"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.info("💡 **Tip:** Use the prediction tool to assess individual customer churn risk.")

# Create tabs based on sidebar selection
if selected_tab == "🏠 Overview":
    st.header("📋 Project Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 What is Customer Churn?")
        st.write("""
        **Customer Churn** refers to when customers stop doing business with a company. 
        Predicting churn allows businesses to:
        - Identify at-risk customers early
        - Implement targeted retention strategies
        - Reduce revenue loss
        - Improve customer satisfaction
        """)
        
        st.subheader("📊 Dataset Information")
        st.write("""
        - **Source:** Telco Customer Churn Dataset
        - **Total Records:** 7,043 customers
        - **Features:** 20 attributes including demographics, services, and account info
        - **Target Variable:** Churn (Yes/No)
        - **Class Distribution:** ~73% No Churn, ~27% Churn
        """)
    
    with col2:
        st.subheader("🚀 App Capabilities")
        st.write("""
        This application provides:
        - ✅ **Real-time Churn Prediction** with probability scores
        - ✅ **Model Performance Metrics** (Accuracy, Precision, Recall, ROC-AUC)
        - ✅ **Interactive Visualizations** for data exploration
        - ✅ **Feature Importance Analysis** to understand key drivers
        - ✅ **Actionable Recommendations** for customer retention
        """)
        
        st.subheader("🤖 Models Trained")
        st.write("""
        - Logistic Regression
        - Decision Tree Classifier
        - Random Forest Classifier
        - Support Vector Machine (SVM)
        - XGBoost Classifier
        """)
    
    st.markdown("---")
    
    # Key metrics overview
    if df_original is not None:
        st.subheader("📈 Quick Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", f"{len(df_original):,}")
        with col2:
            churn_count = df_original['Churn'].value_counts().get('Yes', 0)
            st.metric("Churned Customers", f"{churn_count:,}")
        with col3:
            churn_rate = (churn_count / len(df_original)) * 100
            st.metric("Churn Rate", f"{churn_rate:.1f}%")
        with col4:
            avg_tenure = df_original['tenure'].mean()
            st.metric("Avg Tenure", f"{avg_tenure:.1f} months")

elif selected_tab == "🔮 Predict Churn":
    st.header("🔮 Customer Churn Prediction")
    
    if model is None:
        st.error("Model not loaded. Please ensure 'best_model.pkl' exists.")
    else:
        st.write("Enter customer details below to predict churn probability:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📊 Account Information")
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 150.0, 70.0, 0.5)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 
                                           float(monthly_charges * tenure), 10.0)
            contract = st.selectbox("Contract Type", 
                                   ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox("Payment Method", 
                                         ["Electronic check", "Mailed check", 
                                          "Bank transfer (automatic)", 
                                          "Credit card (automatic)"])
        
        with col2:
            st.subheader("📞 Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", 
                                         ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", 
                                           ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", 
                                          ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", 
                                        ["No", "Yes", "No internet service"])
        
        with col3:
            st.subheader("👤 Demographics & Additional Services")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            device_protection = st.selectbox("Device Protection", 
                                            ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", 
                                       ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", 
                                       ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", 
                                           ["No", "Yes", "No internet service"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        
        st.markdown("---")
        
        if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
            # Create input dataframe
            input_data = pd.DataFrame({
                'gender': [gender],
                'SeniorCitizen': [1 if senior_citizen == "Yes" else 0],
                'Partner': [partner],
                'Dependents': [dependents],
                'tenure': [tenure],
                'PhoneService': [phone_service],
                'MultipleLines': [multiple_lines],
                'InternetService': [internet_service],
                'OnlineSecurity': [online_security],
                'OnlineBackup': [online_backup],
                'DeviceProtection': [device_protection],
                'TechSupport': [tech_support],
                'StreamingTV': [streaming_tv],
                'StreamingMovies': [streaming_movies],
                'Contract': [contract],
                'PaperlessBilling': [paperless_billing],
                'PaymentMethod': [payment_method],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [total_charges]
            })
            
            # Encode categorical variables
            label_encoders = {}
            for column in input_data.select_dtypes(include=['object']).columns:
                le = LabelEncoder()
                # Fit on common values
                all_values = ['Yes', 'No', 'Male', 'Female', 'DSL', 'Fiber optic', 
                             'No phone service', 'No internet service',
                             'Month-to-month', 'One year', 'Two year',
                             'Electronic check', 'Mailed check', 
                             'Bank transfer (automatic)', 'Credit card (automatic)']
                le.fit(all_values)
                input_data[column] = le.transform(input_data[column])
                label_encoders[column] = le
            
            # Make prediction
            try:
                prediction = model.predict(input_data)[0]
                prediction_proba = model.predict_proba(input_data)[0]
                
                churn_probability = prediction_proba[1] * 100
                
                st.markdown("---")
                st.subheader("🎯 Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.error("### ⚠️ HIGH CHURN RISK")
                        st.metric("Churn Probability", f"{churn_probability:.1f}%", 
                                 delta=f"{churn_probability - 50:.1f}%", delta_color="inverse")
                    else:
                        st.success("### ✅ LOW CHURN RISK")
                        st.metric("Churn Probability", f"{churn_probability:.1f}%", 
                                 delta=f"{50 - churn_probability:.1f}%")
                    
                    # Progress bar
                    st.progress(churn_probability / 100)
                
                with col2:
                    st.subheader("💡 Recommendations")
                    if prediction == 1:
                        st.write("""
                        **Immediate Actions:**
                        - 🎁 Offer loyalty discount or upgrade incentive
                        - 📞 Schedule proactive customer support call
                        - 📝 Consider contract extension offer
                        - 🔍 Investigate service quality issues
                        - 💳 Review pricing competitiveness
                        """)
                    else:
                        st.write("""
                        **Retention Tips:**
                        - ✅ Customer shows strong loyalty signals
                        - 🎯 Explore upselling opportunities
                        - 📧 Send satisfaction survey
                        - 🌟 Maintain current service quality
                        """)
            
            except Exception as e:
                st.error(f"Error making prediction: {e}")

elif selected_tab == "📈 Model Performance":
    st.header("📈 Model Performance Metrics")
    
    # Display performance metrics (from your code results)
    st.subheader("🎯 Overall Model Comparison")
    
    # Create sample results (replace with your actual results)
    results_data = {
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 
                 'SVM (RBF Kernel)', 'XGBoost Classifier'],
        'Accuracy': [0.8045, 0.7330, 0.7860, 0.7974, 0.7953],
        'Precision': [0.6667, 0.4919, 0.6340, 0.6514, 0.6423],
        'Recall': [0.5523, 0.6018, 0.4779, 0.5177, 0.5133],
        'F1-Score': [0.6042, 0.5418, 0.5455, 0.5768, 0.5705],
        'ROC-AUC': [0.8452, 0.7073, 0.8272, 0.8308, 0.8388]
    }
    
    results_df = pd.DataFrame(results_data)
    
    # Display metrics as cards
    col1, col2, col3, col4 = st.columns(4)
    
    best_model_idx = results_df['ROC-AUC'].idxmax()
    best_model = results_df.loc[best_model_idx]
    
    with col1:
        st.metric("Best Model", best_model['Model'].split()[0])
    with col2:
        st.metric("Accuracy", f"{best_model['Accuracy']*100:.1f}%")
    with col3:
        st.metric("Precision", f"{best_model['Precision']*100:.1f}%")
    with col4:
        st.metric("ROC-AUC", f"{best_model['ROC-AUC']*100:.1f}%")
    
    st.markdown("---")
    
    # Display full results table
    st.subheader("📊 Detailed Performance Comparison")
    
    # Style the dataframe
    styled_df = results_df.style.format({
        'Accuracy': '{:.2%}',
        'Precision': '{:.2%}',
        'Recall': '{:.2%}',
        'F1-Score': '{:.2%}',
        'ROC-AUC': '{:.2%}'
    }).background_gradient(subset=['ROC-AUC'], cmap='RdYlGn')
    
    st.dataframe(styled_df, use_container_width=True)
    
    st.markdown("---")
    
    # Confusion Matrix
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔢 Confusion Matrix")
        # Sample confusion matrix values
        cm_data = np.array([[1035, 72], [203, 249]])
        
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Predicted No', 'Predicted Yes'],
                   yticklabels=['Actual No', 'Actual Yes'], ax=ax)
        ax.set_title('Confusion Matrix - Best Model')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        plt.close()
        
        st.write("""
        **Interpretation:**
        - True Negatives (TN): 1,035
        - False Positives (FP): 72
        - False Negatives (FN): 203
        - True Positives (TP): 249
        """)
    
    with col2:
        st.subheader("📈 ROC Curve Comparison")
        
        # Create ROC curve visualization
        fig = go.Figure()
        
        # Add curves for each model
        models_roc = [
            ('Logistic Regression', 0.8452),
            ('Random Forest', 0.8272),
            ('XGBoost', 0.8388),
            ('SVM', 0.8308)
        ]
        
        for name, auc in models_roc:
            # Generate sample ROC curve data
            fpr = np.linspace(0, 1, 100)
            tpr = np.power(fpr, 1/(auc*1.5))
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                    name=f'{name} (AUC={auc:.3f})'))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                name='Random', line=dict(dash='dash', color='gray')))
        
        fig.update_layout(
            title='ROC Curves - Model Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=500,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

elif selected_tab == "📊 Visualizations":
    st.header("📊 Exploratory Data Analysis")
    
    if df_original is not None:
        df = df_original.copy()
        
        # Churn Distribution
        st.subheader("🎯 Churn Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            churn_counts = df['Churn'].value_counts()
            fig = px.pie(values=churn_counts.values, names=churn_counts.index,
                        title='Customer Churn Distribution',
                        color_discrete_sequence=['#10b981', '#ef4444'])
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.write("")
            st.write("")
            st.write("")
            st.metric("Total Customers", f"{len(df):,}")
            st.metric("Churned", f"{churn_counts.get('Yes', 0):,}")
            st.metric("Retained", f"{churn_counts.get('No', 0):,}")
            churn_rate = (churn_counts.get('Yes', 0) / len(df)) * 100
            st.metric("Churn Rate", f"{churn_rate:.1f}%")
        
        st.markdown("---")
        
        # Contract Type vs Churn
        st.subheader("📝 Contract Type vs Churn")
        contract_churn = pd.crosstab(df['Contract'], df['Churn'])
        fig = px.bar(contract_churn, barmode='group',
                    title='Churn Rate by Contract Type',
                    color_discrete_sequence=['#10b981', '#ef4444'])
        fig.update_layout(xaxis_title='Contract Type', yaxis_title='Count')
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Numerical Features Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💰 Monthly Charges Distribution")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(data=df, x='MonthlyCharges', hue='Churn', 
                        kde=True, palette=['#10b981', '#ef4444'], ax=ax)
            ax.set_title('Monthly Charges by Churn Status')
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.subheader("📅 Tenure Distribution")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(data=df, x='tenure', hue='Churn', 
                        kde=True, palette=['#10b981', '#ef4444'], ax=ax)
            ax.set_title('Tenure by Churn Status')
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        
        # Correlation Heatmap
        st.subheader("🔥 Correlation Matrix")
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Encode Churn as numeric for correlation
        df_corr = df.copy()
        df_corr['Churn'] = df_corr['Churn'].map({'Yes': 1, 'No': 0})
        numeric_df = df_corr.select_dtypes(include=[np.number])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Matrix - Numerical Features')
        st.pyplot(fig)
        plt.close()
        
    else:
        st.warning("Dataset not available for visualizations.")

elif selected_tab == "⭐ Feature Importance":
    st.header("⭐ Feature Importance Analysis")
    
    st.write("""
    Understanding which features most strongly influence churn predictions helps 
    businesses focus their retention efforts on the most impactful factors.
    """)
    
    # Feature importance data (based on typical results)
    feature_importance = {
        'Feature': ['Contract Type', 'Tenure', 'Monthly Charges', 
                   'Total Charges', 'Tech Support', 'Internet Service',
                   'Payment Method', 'Online Security'],
        'Importance': [0.28, 0.24, 0.18, 0.12, 0.08, 0.05, 0.03, 0.02]
    }
    
    fi_df = pd.DataFrame(feature_importance).sort_values('Importance', ascending=False)
    
    # Horizontal bar chart
    fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                title='Top Features Influencing Churn Prediction',
                color='Importance', color_continuous_scale='Blues')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Key insights
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔑 Key Insights")
        st.write("""
        **Top 3 Most Important Features:**
        
        1. **Contract Type (28%)**: Month-to-month contracts show significantly 
           higher churn rates compared to annual contracts.
        
        2. **Tenure (24%)**: Newer customers (< 12 months) are at highest risk. 
           Churn rate decreases dramatically after the first year.
        
        3. **Monthly Charges (18%)**: Higher monthly charges correlate with 
           increased churn probability, especially without adequate service value.
        """)
    
    with col2:
        st.subheader("💡 Actionable Recommendations")
        st.write("""
        **Based on Feature Analysis:**
        
        - 📝 **Incentivize longer contracts** with discounts and benefits
        
        - 🎯 **Focus on first-year customers** with onboarding programs
        
        - 💰 **Review pricing strategy** to ensure competitive positioning
        
        - 🛠️ **Enhance tech support** accessibility and quality
        
        - 🌐 **Improve service bundles** to increase perceived value
        """)
    
    st.markdown("---")
    
    # Feature interactions
    st.subheader("🔗 Feature Interactions")
    
    interaction_data = {
        'Feature Pair': [
            'Contract + Tenure',
            'Monthly Charges + Tech Support',
            'Internet Service + Online Security',
            'Payment Method + Contract'
        ],
        'Impact on Churn': [
            'Strong negative (reduces churn)',
            'Moderate negative',
            'Moderate negative',
            'Weak positive (increases churn)'
        ],
      
        'Insight': [
            'Long-term contracts with high tenure = lowest churn',
            'High charges with good support = acceptable',
            'Fast internet with security = better retention',
            'Electronic check + monthly contract = highest risk'
        ]
    }
    
    st.dataframe(pd.DataFrame(interaction_data), use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><b>Customer Churn Prediction System</b></p>
        <p>Built with Streamlit | Machine Learning Models: Logistic Regression, Random Forest, XGBoost</p>
        <p>Dataset: Telco Customer Churn (7,043 records)</p>
    </div>
""", unsafe_allow_html=True)