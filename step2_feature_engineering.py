import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
import time

def run_enterprise_feature_engineering():
    start_time = time.time()
    print("📂 Loading 600,000 Enterprise Claims Data...")
    df = pd.read_csv('enterprise_claims_input.csv')
    
    print("\n⏱️ --- 1. TIME FEATURE ENGINEERING ---")
    df['Admission_Date'] = pd.to_datetime(df['Admission_Date'])
    df['Discharge_Date'] = pd.to_datetime(df['Discharge_Date'])
    df['Length_of_Stay_Days'] = (df['Discharge_Date'] - df['Admission_Date']).dt.days
    # If same day discharge, make it 1 to avoid dividing by zero later
    df['Length_of_Stay_Days'] = df['Length_of_Stay_Days'].replace(0, 1) 
    print("Calculated 'Length_of_Stay_Days'.")

    print("\n🕸️ --- 2. GRAPH FEATURE ENGINEERING (Building the Spiderweb) ---")
    print("Mapping 600,000 Patient-Physician-Hospital connections...")
    G = nx.Graph()
    
    # Edges: Patient to Physician
    patient_doc_edges = list(zip(df['Insured_Patient_Full_Name'], df['Attending_Physician_Name']))
    G.add_edges_from(patient_doc_edges)
    
    # Edges: Physician to Hospital
    doc_hosp_edges = list(zip(df['Attending_Physician_Name'], df['Hospital_Facility_Name']))
    G.add_edges_from(doc_hosp_edges)

    print(f"Graph Built! Nodes: {G.number_of_nodes():,} | Edges: {G.number_of_edges():,}")
    
    print("Calculating Degree Centrality (Finding the 'Hubs' of the fraud rings)...")
    centrality = nx.degree_centrality(G)
    df['Physician_Centrality'] = df['Attending_Physician_Name'].map(centrality)
    df['Hospital_Centrality'] = df['Hospital_Facility_Name'].map(centrality)
    
    print("Calculating Patient-Physician Visit Frequencies...")
    visit_counts = df.groupby(['Insured_Patient_Full_Name', 'Attending_Physician_Name']).size().reset_index(name='Patient_Physician_Visits')
    df = pd.merge(df, visit_counts, on=['Insured_Patient_Full_Name', 'Attending_Physician_Name'], how='left')

    print("\n🚨 --- 3. FINANCIAL ANOMALY DETECTION (Isolation Forest) ---")
    print("Scanning all 600k rows for Upcoding and Fake Pharmacy bills...")
    financial_features = df[[
        'Total_Claim_Amount', 
        'Pre_Hospitalization_Expense_Amount',
        'Inpatient_Hospitalization_Expense_Amount', 
        'Post_Hospitalization_Expense_Amount',
        'Number_of_Bills_Submitted',
        'Length_of_Stay_Days'
    ]].fillna(0)
    
    iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
    df['Financial_Anomaly_Score'] = iso_forest.fit_predict(financial_features) 
    df['Financial_Anomaly_Raw'] = iso_forest.decision_function(financial_features) 

    print("\n --- 4. EXPORTING ENGINEERED DATA ---")
    
    df.to_csv('engineered_enterprise_features.csv', index=False)
    
    end_time = time.time()
    print(f"SUCCESS: Step 2 Complete in {round(end_time - start_time, 2)} seconds!")
    print("The data is now mathematically enriched and ready for the XGBoost Brain.")

if __name__ == "__main__":
    run_enterprise_feature_engineering()