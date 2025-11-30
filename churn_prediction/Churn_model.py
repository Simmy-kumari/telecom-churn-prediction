
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve)
import pickle

#loading the dataset
df = pd.read_csv(f"WA_Fn-UseC_-Telco-Customer-Churn (1).csv")

#viewing the first 5 rows of the dataset
df.head()
#viewing the last 5 rows of the dataset
df.tail()

#setting display option to view all columns
pd.set_option('display.max_columns', None)

# checking the statistical summary of the dataset
df.describe()

#checking the info of the dataset
df.info()

#checking the shape of the dataset
df.shape

#checking for missing values
print(df.isnull().sum())


#droping the column which is not useful for the analysis
df = df.drop(columns = ['customerID'])

#viewing the first 2 rows of the dataset
df.head(2)


#printing the uniques values of each columns
for col in df.columns:
    print(col, df[col].unique())
    print()

# handling missing values in TotalCharges column
df[df["TotalCharges"] == " "]

#checking how many spaces are there in TotalCharges column
len(df[df["TotalCharges"] == " "])

#replacing the spaces with 0.0
df["TotalCharges"] = df["TotalCharges"].replace({" ":"0.0"})

#converting the TotalCharges column to float type
df["TotalCharges"] = df["TotalCharges"].astype(float)


#seperate the numerical and categorical values
numeric_cols = df.select_dtypes(include=['int64','float64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns
print("Numeric columns:", list(numeric_cols))
print("\nCategorical columns:", list(categorical_cols))


#checking the class distribution of target variable
print(df['Churn'].value_counts())


#distribution of numerical features
columns_name = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444']

def plot_histogram(df, columns_name, colors):
    for col, color in zip(columns_name, colors):
        plt.figure(figsize=(5,3))
        sns.histplot(df[col], kde=True, color=color)
        plt.title(f"Distribution of {col}")

        # Mean & Median
        col_mean = df[col].mean()
        col_median = df[col].median()

        # Vertical lines
        plt.axvline(col_mean, color="black", linestyle="--", label="Mean")
        plt.axvline(col_median, color="brown", linestyle="-", label="Median")

        plt.legend()
        plt.tight_layout()
        plt.show()
plot_histogram(df, columns_name, colors)


# visualize outliers for numerical columns
for i, col in enumerate(numeric_cols):
    plt.figure(figsize=(5,3))
    sns.boxplot(y=df[col], color=colors[i % len(colors)])
    plt.title(f'Boxplot of {col}')
    plt.xlabel(col)
    plt.ylabel("Values")
    plt.grid(False)
    plt.tight_layout()
    plt.show()

# outlier detection using Z-score
from scipy import stats
z_scores = stats.zscore(df[numeric_cols])
abs_z_scores =  abs(z_scores)
outlier_mask = (abs_z_scores > 3)
print("\n outliers detected (True = outlier):")
print(outlier_mask)


# Correlation matrix- heatmap
plt.figure(figsize=(8, 4))
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',)
plt.title('Correlation Matrix - Numerical Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()



#categorical representation
object_cols= df.select_dtypes(include=['object']).columns.tolist()
    
for col in object_cols:
    plt.figure(figsize=(5,3))
    df[col].value_counts().plot(kind='bar', color='#3b82f6')
    plt.title(f"Count Plot for {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


# Create a copy for preprocessing
df_clean = df.copy()

print("=== Data Cleaning Process ===")
print(f"Original shape: {df_clean.shape}")


#label encoder for target column
df["Churn"] = df["Churn"].replace({"Yes":1, "No":0})

#check the distribution of target variable after encoding
print(df["Churn"].value_counts())


# Label encode categorical columns
label_encoders = {}
for column in df.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column].astype(str))
    label_encoders[column] = le

print(df.head())


# Save the Label Encoded data to CSV
df.to_csv("label_encoded_data.csv", index=False)

print(" Label Encoded dataset saved as 'label_encoded_data.csv'")


# Read back the file to verify
encoded_df = pd.read_csv("label_encoded_data.csv")
encoded_df.head()

#features scaling
from sklearn.preprocessing import MinMaxScaler, StandardScaler
# ----- Normalization (Min-Max Scaling: scales values between 0 and 1) -----
minmax_scaler = MinMaxScaler()
normalized_df = pd.DataFrame(minmax_scaler.fit_transform(df), columns=df.columns)

# ----- Standardization (Z-score Scaling: mean = 0, std = 1) -----
standard_scaler = StandardScaler()
standardized_df = pd.DataFrame(standard_scaler.fit_transform(df), columns=df.columns)

# Save the scaled datasets
normalized_df.to_csv("normalized_data.csv", index=False)
standardized_df.to_csv("standardized_data.csv", index=False)


from sklearn.feature_selection import SelectKBest, chi2

print("\n--- FEATURE SELECTION USING CHI-SQUARE ---")

# ensure X and y are defined (use the label-encoded dataframe `df`)
# X = features, y = target
X = df.drop(columns=['Churn'])
y = df['Churn']

# 1. Convert categorical columns using one-hot encoding
X_encoded = pd.get_dummies(X, drop_first=True)

# 2. Chi-square needs non-negative values → shift data if needed
X_non_negative = X_encoded - X_encoded.min().min() + 0.01

# 3. Select top k features
k = min(8, X_non_negative.shape[1])    # choose top 8 or all if fewer
selector = SelectKBest(score_func=chi2, k=k)
X_selected = selector.fit_transform(X_non_negative, y)

# 4. Get selected feature names
selected_features = X_encoded.columns[selector.get_support()].tolist()

print(f"Top {k} selected features:")
for f in selected_features:
    print(" -", f)


#split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f" Dataset Splitting Complete!")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape:  {X_test.shape}")
print(f"  Split ratio: 80% - 20%")


print(y_train.value_counts())

#synthetic minority oversampling technique (SMOTE) for balancing the dataset
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(y_train_smote.value_counts())

models = {
    "Logistic Regression": LogisticRegression( random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM (RBF Kernel)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    "XGBoost Classifier": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
}

# ---------------------------------------------------------
# 3. Train all models
# ---------------------------------------------------------
trained_models = {}

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"✓ {name} trained successfully!\n")

print("\n=== All Models Trained Successfully ===")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

print("=== Model Evaluation ===")
print("\nEvaluating model performance...\n")

# Ensure y_test is numeric 0/1 (handles string labels if present)
if y_test.dtype == object:
    try:
        y_test_numeric = y_test.map({"No": 0, "Yes": 1})
    except:
        y_test_numeric = y_test.astype(int)
else:
    y_test_numeric = y_test

# Store results
results = []

# For ROC curve plotting
plt.figure(figsize=(8, 6))

for name, model in trained_models.items():
    
    print(f"Evaluating {name}...")
    
    # Predictions
    y_pred = model.predict(X_test)

    # Probability predictions
    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    except:
        # For models without predict_proba (rare if probability=True), try decision_function
        try:
            y_pred_proba = model.decision_function(X_test)
            # scale decision function to [0,1]
            y_pred_proba = (y_pred_proba - y_pred_proba.min()) / (y_pred_proba.max() - y_pred_proba.min())
        except:
            y_pred_proba = np.zeros(len(y_test_numeric))

    # Metrics (use numeric labels)
    accuracy = accuracy_score(y_test_numeric, y_pred)
    precision = precision_score(y_test_numeric, y_pred, pos_label=1)
    recall = recall_score(y_test_numeric, y_pred, pos_label=1)
    f1 = f1_score(y_test_numeric, y_pred, pos_label=1)

    try:
        roc_auc = roc_auc_score(y_test_numeric, y_pred_proba)
    except:
        roc_auc = 0.0

    # ROC Curve
    try:
        fpr, tpr, _ = roc_curve(y_test_numeric, y_pred_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
    except:
        pass

    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })

# Create results dataframe
results_df = pd.DataFrame(results)
results_df = results_df.round(4)

print("\n=== Model Performance Comparison ===")
print(results_df.to_string(index=False))


# ---------------------
# ROC CURVE PLOT
# ---------------------
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve Comparison (All Models)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

# Identify the best model based on ROC-AUC
best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
print(f"\n Best Model Based on ROC-AUC: {best_model_name}")

best_model = trained_models[best_model_name]
# Classification Report (Logistic Regression)
print("\n=== Detailed Classification Report (Logistic Regression) ===")

logreg = trained_models.get("Logistic Regression")
if logreg is None:
    print("Logistic Regression model not found in trained_models.")
else:
    # ensure y_test is numeric 0/1
    if y_test.dtype == object:
        try:
            y_test_numeric = y_test.map({"No": 0, "Yes": 1})
        except:
            y_test_numeric = y_test.astype(int)
    else:
        y_test_numeric = y_test

    y_pred_logreg = logreg.predict(X_test)
    print(classification_report(y_test_numeric, y_pred_logreg, target_names=['No', 'Yes']))

    # ROC-AUC (optional for binary classification)
    if hasattr(logreg, "predict_proba") and len({'No','Yes'}) == 2:
        y_pred_prob = logreg.predict_proba(X_test)[:, 1]
        try:
            roc_auc = roc_auc_score(y_test_numeric, y_pred_prob)
            print(f"ROC-AUC Score: {roc_auc:.4f}")
        except Exception as e:
            print("ROC-AUC could not be computed:", e)


# Confusion Matrix for Best Model
# Predict using the best model
y_pred = best_model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Plot Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Predicted No", "Predicted Yes"],
            yticklabels=["Actual No", "Actual Yes"])

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Save the best model using pickle
import pickle

with open("best_model.pkl", "wb") as file:
    pickle.dump(best_model, file)



