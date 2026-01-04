# ===================== IMPORTS =====================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Stroke Prediction Dashboard",
    layout="wide"
)

st.title("Early Heart Stroke Prediction Using Machine Learning Analytics Dashboard")
st.markdown(
   """
    This dashboard provides **end-to-end insights** from data exploration
    to machine learning model evaluation for **early stroke risk prediction**.
    """
)

# ===================== LOAD DATA =====================
@st.cache_data
def load_data():
    return pd.read_csv("healthcare-stroke-dataset.csv")

df = load_data()

custom_palette = ['blue', 'orange', 'green', 'red', 'violet']

# ===================== TRAIN MODELS =====================
@st.cache_resource
def train_models(df):
    df = df.copy()

    df.drop(columns=["id"], inplace=True)
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    df = pd.get_dummies(
        df,
        columns=['gender', 'ever_married', 'Residence_type'],
        drop_first=True
    )

    df = pd.get_dummies(
        df,
        columns=["work_type", "smoking_status"],
        drop_first=True
    )

    X = df.drop("stroke", axis=1)
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_res = scaler.fit_transform(X_train_res)
    X_test = scaler.transform(X_test)

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_res, y_train_res)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    rf_model.fit(X_train_res, y_train_res)

    return (
        lr_model, rf_model,
        X.columns,
        X_train_res, y_train_res,
        X_test, y_test
    )

lr_model, rf_model, feature_names, X_train_res, y_train_res, X_test, y_test = train_models(df)

y_train_pred_lr = lr_model.predict(X_train_res)
y_train_pred_rf = rf_model.predict(X_train_res)

y_pred_lr = lr_model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

y_prob_lr = lr_model.predict_proba(X_test)[:, 1]
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# ===================== SIDEBAR =====================
st.sidebar.header("Navigation")
section = st.sidebar.radio(
    "Select Section",
    [
        "Dataset Overview",
        "Exploratory Data Analysis",
        "Risk Factor Analysis",
        "Model Evaluation",
        "Feature Importance",
        "Final Insights"
    ]
)

# ===================== DATASET OVERVIEW =====================
if section == "Dataset Overview":
    st.header("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Stroke Cases", int(df["stroke"].sum()))

    st.subheader("Sample Data")
    st.dataframe(df.head())

    st.subheader("Target Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x="stroke", data=df, palette=["#4CAF50", "#F44336"], ax=ax)
    ax.set_xlabel("Stroke (0 = No, 1 = Yes)")
    ax.set_ylabel("Count")
    ax.set_title("Stroke vs No Stroke Distribution")
    st.pyplot(fig)

    st.info(
        "The dataset is imbalanced with few stroke cases, "
        "which can bias machine learning models."
    )

# ===================== EDA =====================
elif section == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull(), cbar=False, ax=ax)
    ax.set_title("Missing Values Heatmap")
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Age Distribution")

        # Create age groups
        age_bins = pd.cut(
        df["age"],
        bins=[0, 20, 30, 40, 50, 60, 70, 80, 100]
        )

        age_counts = age_bins.value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar(age_counts.index.astype(str), age_counts.values, color="blue")

        ax.set_xlabel("Age Group")
        ax.set_ylabel("Count")
        ax.set_title("Age Distribution (Age Groups)")
        plt.xticks(rotation=45)

        st.pyplot(fig)


    with col2:
        st.subheader("Gender Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="gender", data=df, palette=custom_palette, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    coll1, coll2 = st.columns(2)    
    with coll1:
        st.subheader("Work Type Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="work_type", data=df, palette=custom_palette, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    with coll2:
        st.subheader("Smoking Status Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="smoking_status", data=df, palette=custom_palette, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

# ===================== RISK FACTOR ANALYSIS =====================
elif section == "Risk Factor Analysis":
    st.header("⚕️ Risk Factor Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Age vs Stroke")
        fig, ax = plt.subplots()
        sns.barplot(x="stroke", y="age", data=df, palette=["blue", "orange"], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    with col2:
        st.subheader("Average BMI vs Stroke")
        fig, ax = plt.subplots()
        sns.barplot(x="stroke", y="bmi", data=df, palette=["blue", "orange"], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    coll1, coll2 = st.columns(2)
    with coll1:
        st.subheader("Smoking Status vs Stroke")
        fig, ax = plt.subplots()
        sns.countplot(x="smoking_status", hue="stroke", data=df, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with coll2:
        st.subheader("Work Type vs Stroke")
        fig, ax = plt.subplots()
        sns.countplot(x="work_type", hue="stroke", data=df, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Hypertension vs Stroke")
        fig, ax = plt.subplots()
        sns.countplot(x="hypertension", hue="stroke", data=df, palette=custom_palette, ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Residence Type vs Stroke")
        fig, ax = plt.subplots()
        sns.countplot(x="Residence_type", hue="stroke", data=df, ax=ax)
        st.pyplot(fig)

# ===================== MODEL EVALUATION =====================
elif section == "Model Evaluation":
    
    metrics_df = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [
            accuracy_score(y_test, y_pred_lr),
            accuracy_score(y_test, y_pred_rf)
        ],
        "Precision": [
            precision_score(y_test, y_pred_lr),
            precision_score(y_test, y_pred_rf)
        ],
        "Recall": [
            recall_score(y_test, y_pred_lr),
            recall_score(y_test, y_pred_rf)
        ],
        "F1 Score": [
            f1_score(y_test, y_pred_lr),
            f1_score(y_test, y_pred_rf)
        ],
        "ROC-AUC": [
            roc_auc_score(y_test, y_prob_lr),
            roc_auc_score(y_test, y_prob_rf)
        ]
    })

    st.subheader("Model Performance Comparison")
    st.dataframe(metrics_df)

    fig, ax = plt.subplots()
    metrics_df.set_index("Model").plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.legend(loc="center")
    st.pyplot(fig)

# ===================== TRAIN vs TEST =====================
elif section == "Train vs Test Comparison":

    st.header("Train vs Test Performance")

    train_test_df = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Train Recall": [
            recall_score(y_train_res, y_train_pred_lr),
            recall_score(y_train_res, y_train_pred_rf)
        ],
        "Test Recall": [
            recall_score(y_test, y_test_pred_lr),
            recall_score(y_test, y_test_pred_rf)
        ]
    })

    st.dataframe(train_test_df)

    fig, ax = plt.subplots()
    train_test_df.set_index("Model").plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Train vs Test Recall Comparison")
    st.pyplot(fig)


# ===================== FEATURE IMPORTANCE =====================
elif section == "Feature Importance":
    st.header("Feature Importance (Random Forest)")

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_
    }).sort_values(by="Importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x="Importance",
        y="Feature",
        data=feature_df,
        palette=custom_palette,
        ax=ax
    )
    ax.set_title("Top 10 Important Features for Stroke Prediction")
    st.pyplot(fig)

# ===================== FINAL INSIGHTS =====================
else:
    st.header("Final Project Insights")

    st.success(
        """
        ✔ The dataset was highly imbalanced; SMOTE significantly improved model learning  
        ✔ Age, hypertension, glucose level, and heart disease are the strongest predictors  
        ✔ Random Forest achieved higher Recall and ROC-AUC than Logistic Regression  
        ✔ Recall was prioritized to minimize false negatives  
        """
    )
    st.markdown(
        """
        ### 🏁 Conclusion
        This project demonstrates how **machine learning + medical data**
        can assist in **early stroke risk prediction**, enabling preventive
        healthcare decisions.
        """
    )