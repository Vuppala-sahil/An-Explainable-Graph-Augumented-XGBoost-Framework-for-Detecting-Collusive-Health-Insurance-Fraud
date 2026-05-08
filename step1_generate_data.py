import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import time

fake = Faker('en_IN')

def generate_messy_research_dataset(num_records=600000):
    start_time = time.time()
    print(f" Generating {num_records:,} Complex, 'Messy' Enterprise Claims...")

    n_hospitals = 2000
    n_physicians = 10000
    n_patients = 250000 

    hospitals = [f"{fake.company()} Care" for _ in range(n_hospitals)]
    physicians = [f"Dr. {fake.first_name()} {fake.last_name()}" for _ in range(n_physicians)]
    patients = [f"{fake.first_name()} {fake.last_name()}" for _ in range(n_patients)]
    
    diagnoses = ['Viral Fever', 'Dengue', 'Appendicitis', 'Cataract', 'Knee Replacement', 'Cardiac Arrest', 'COVID-19', 'Fracture']
    procedures = ['General Ward', 'IV Fluids', 'Appendectomy', 'Lens Implant', 'Joint Surgery', 'Angioplasty', 'Ventilator Support', 'Plaster Cast']

    bad_hospitals = np.random.choice(hospitals, 50, replace=False)
    bad_physicians = np.random.choice(physicians, 200, replace=False)

    print("Assembling Base DataFrame...")
    df = pd.DataFrame({
        'Claim_Reference_Number': [f"CLM-{np.random.randint(10000000, 99999999)}" for _ in range(num_records)],
        'Insurance_Policy_Number': [f"POL-{np.random.randint(100000, 999999)}" for _ in range(num_records)],
        'Insured_Patient_Full_Name': np.random.choice(patients, num_records),
        'Hospital_Facility_Name': np.random.choice(hospitals, num_records),
        'Attending_Physician_Name': np.random.choice(physicians, num_records),
        'Primary_Diagnosis': np.random.choice(diagnoses, num_records),
        'Procedure_Performed': np.random.choice(procedures, num_records),
        'Hospital_Network_Status': np.random.choice(['In-Network', 'Out-of-Network'], num_records, p=[0.8, 0.2]),
        
        
        'Pre_Hospitalization_Expense_Amount': np.abs(np.random.normal(5000, 4000, num_records)).round(2),
        'Inpatient_Hospitalization_Expense_Amount': np.abs(np.random.normal(60000, 80000, num_records)).round(2),
        'Post_Hospitalization_Expense_Amount': np.abs(np.random.normal(3000, 2000, num_records)).round(2),
        'Number_of_Bills_Submitted': np.random.randint(1, 5, num_records),
        'Stay_Days': np.random.randint(1, 10, num_records)
    })

    base_dates = [datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 700)) for _ in range(num_records)]
    df['Admission_Date'] = pd.to_datetime(base_dates)
    df['Discharge_Date'] = df['Admission_Date'] + pd.to_timedelta(df['Stay_Days'], unit='D')
    df['Fraud_Flag'] = 0

    print("Injecting Camouflaged Fraud Patterns (~4% of data)...")
    
    
    mask_ring = df['Hospital_Facility_Name'].isin(bad_hospitals) & df['Attending_Physician_Name'].isin(bad_physicians)
    df.loc[mask_ring, 'Fraud_Flag'] = 1
    df.loc[mask_ring, 'Inpatient_Hospitalization_Expense_Amount'] = np.abs(np.random.normal(250000, 100000, mask_ring.sum())).round(2)
    df.loc[mask_ring, 'Number_of_Bills_Submitted'] = np.random.randint(8, 15, mask_ring.sum())

   
    mask_upcode = (df['Fraud_Flag'] == 0) & (np.random.rand(num_records) < 0.02)
    df.loc[mask_upcode, 'Fraud_Flag'] = 1
    df.loc[mask_upcode, 'Stay_Days'] = 1
    df.loc[mask_upcode, 'Discharge_Date'] = df.loc[mask_upcode, 'Admission_Date'] + pd.to_timedelta(1, unit='D')
    df.loc[mask_upcode, 'Inpatient_Hospitalization_Expense_Amount'] = np.abs(np.random.normal(150000, 50000, mask_upcode.sum())).round(2)

    df['Total_Claim_Amount'] = (df['Pre_Hospitalization_Expense_Amount'] + 
                                df['Inpatient_Hospitalization_Expense_Amount'] + 
                                df['Post_Hospitalization_Expense_Amount']).round(2)
    df.drop(columns=['Stay_Days'], inplace=True)

    df.to_csv('enterprise_claims_input.csv', index=False)
    end_time = time.time()
    print(f" SUCCESS: 'Messy' Dataset Generated in {round(end_time - start_time, 2)} seconds!")

if __name__ == "__main__":
    generate_messy_research_dataset()