import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE
import warnings
import time

warnings.filterwarnings('ignore')

def run_research_comparison():
    start_time = time.time()
    print("📂 Loading Engineered Enterprise Data (600,000 rows)...")
    df = pd.read_csv('engineered_enterprise_features.csv')
    
    # 1. Prepare Data
    cols_to_drop = [
        'Claim_Reference_Number', 'Insurance_Policy_Number', 
        'Insured_Patient_Full_Name', 'Hospital_Facility_Name', 
        'Attending_Physician_Name', 'Admission_Date', 'Discharge_Date'
    ]
    X = df.drop(columns=cols_to_drop).drop(columns=['Fraud_Flag'])
    y = df['Fraud_Flag']
    
    print("🔠 Encoding and Scaling Data...")
    categorical_cols = ['Primary_Diagnosis', 'Procedure_Performed', 'Hospital_Network_Status']
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    print("✂️ Splitting Data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)
    
    print("⚖️ Applying SMOTE to balance the training data...")
    smote = SMOTE(random_state=42, n_jobs=-1)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # 2. Define the Models to Compare
    models = {
        "Logistic Regression (Traditional ML)": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        "Random Forest (Standard Ensemble)": RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1),
        "Proposed Framework: Graph-Augmented XGBoost": xgb.XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss', n_jobs=-1
        )
    }
    
    results = []
    
    # 3. Train and Evaluate
    print("\n🧠 Training Models for Research Comparison (This may take 2-3 minutes)...")
    for name, model in models.items():
        print(f"   -> Training {name}...")
        model_start = time.time()
        
        model.fit(X_train_res, y_train_res)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        model_end = time.time()
        print(f"      Done in {round(model_end - model_start, 1)} seconds.")
        
        results.append({
            "Model": name,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4)
        })

    # 4. Print the final Research Table
    results_df = pd.DataFrame(results)
    print("\n" + "="*90)
    print("📊 RESEARCH RESULTS TABLE (COPY THIS FOR YOUR PAPER)")
    print("="*90)
    print(results_df.to_string(index=False))
    print("="*90)
    
    total_time = time.time()
    print(f"\n✅ Comparison Complete! Total Script Time: {round((total_time - start_time)/60, 2)} minutes.")

if __name__ == "__main__":
    run_research_comparison()