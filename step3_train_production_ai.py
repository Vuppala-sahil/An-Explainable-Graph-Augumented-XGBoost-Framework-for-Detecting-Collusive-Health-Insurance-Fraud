import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import warnings
import time

warnings.filterwarnings('ignore')

def train_production_model():
    start_time = time.time()
    print("Loading Engineered Enterprise Data (600,000 rows)...")
    df = pd.read_csv('engineered_enterprise_features.csv')
    
    
    cols_to_drop = [
        'Claim_Reference_Number', 'Insurance_Policy_Number', 
        'Insured_Patient_Full_Name', 'Hospital_Facility_Name', 
        'Attending_Physician_Name', 'Admission_Date', 'Discharge_Date', 'Fraud_Flag'
    ]
    X = df.drop(columns=cols_to_drop)
    y = df['Fraud_Flag']
    
    print("\n Encoding Categorical Variables (Diagnosis, Procedure, Network)...")
    categorical_cols = ['Primary_Diagnosis', 'Procedure_Performed', 'Hospital_Network_Status']
    encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        
   
    joblib.dump(encoders, 'categorical_encoders.pkl') 
    joblib.dump(list(X.columns), 'model_features.pkl') 
    
    print(" Scaling Numerical Data...")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    joblib.dump(scaler, 'scaler.pkl') 
    
    print("\n Splitting Data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)
    
    print(f"   -> Original Training Fraud Ratio: {sum(y_train==1)} Scams / {sum(y_train==0)} Genuine")
    
    print("\n Applying SMOTE to balance the dataset...")
    smote = SMOTE(random_state=42, n_jobs=-1)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"   -> Balanced Training Fraud Ratio: {sum(y_train_res==1)} Scams / {sum(y_train_res==0)} Genuine")
    
    print("\n Training the Production XGBoost AI (Using all CPU Cores)...")
    model = xgb.XGBClassifier(
        n_estimators=150, 
        max_depth=6, 
        learning_rate=0.1, 
        random_state=42, 
        eval_metric='logloss', 
        n_jobs=-1
    )
    model.fit(X_train_res, y_train_res)
    
    
    joblib.dump(model, 'xgboost_fraud_model.pkl')

    print("\n --- PRODUCTION MODEL EVALUATION ---")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    end_time = time.time()
    print(f"\n ALL DONE! Total Time: {round(end_time - start_time, 2)} seconds.")
    print("The XGBoost Brain, Encoders, and Scalers are securely saved and ready for Streamlit!")

if __name__ == "__main__":
    train_production_model()