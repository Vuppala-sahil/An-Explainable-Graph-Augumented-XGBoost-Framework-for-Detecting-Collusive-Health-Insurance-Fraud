import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import networkx as nx
import time
import PyPDF2
import re
import os
from datetime import datetime

# --- 1. SETUP & CSS ---
st.set_page_config(page_title="ClaimSense AI", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    .stApp { 
        background-color: #d9e4f5;
        background-image: linear-gradient(315deg, #d9e4f5 0%, #b5c6e0 74%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2027, #203a43, #2c5364);
        color: white !important;
        box-shadow: 4px 0 15px rgba(0,0,0,0.15);
    }
    [data-testid="stSidebar"] * { color: white !important; }

    h1 { color: #0a192f; font-weight: 800 !important; letter-spacing: -1px; }
    h2, h3, h4 { color: #172a45; font-weight: 600 !important; }

    .stButton > button {
        background-color: #005b96; color: white; border-radius: 4px; border: none; padding: 10px 24px;
        font-weight: 600; box-shadow: 0 4px 10px rgba(0,0,0,0.1); width: 100%; transition: 0.3s;
    }
    .stButton > button:hover { background-color: #03396c; box-shadow: 0 6px 15px rgba(0,0,0,0.2); }

    [data-testid="stMetric"] {
        background-color: white; padding: 15px 20px; border-radius: 6px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1); border-top: 3px solid #005b96;
    }
    [data-testid="stMetricValue"] { color: #0a192f !important; font-weight: 800 !important; }
    
    div[data-baseweb="input"] { background-color: white; border-radius: 4px; border: 1px solid #ced4da; }
    input:disabled { -webkit-text-fill-color: #0a192f !important; font-weight: 600; background-color: #ffffff !important; }
    
    .stTabs [data-baseweb="tab-list"] { border-bottom: none !important; gap: 10px; }
    .stTabs[data-baseweb="tab"] { background-color: #ffffff; border-radius: 4px 4px 0 0; padding: 10px 20px; }
    .stTabs [aria-selected="true"] { border-top: 3px solid #005b96 !important; font-weight: bold; background-color: #f8f9fa; }
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
col_logo, col_title = st.columns([1.5, 10], vertical_alignment="center")
with col_logo:
    if os.path.exists("logo.png"): st.image("logo.png", width=95)
with col_title:
    st.markdown("<h1 style='font-size:46px; margin:0;'>ClaimSense AI</h1>", unsafe_allow_html=True)

st.markdown("""
<p style='color:#005b96; font-size:18px; font-weight:700; margin-top:5px; background:#e1eff6; padding:8px 12px; border-radius:4px; display:inline-block; border: 1px solid #b3cde0;'>
An Explainable Graph-Augmented XGBoost Framework for Detecting Collusive Health Insurance Fraud
</p>
<p style='color:#495057; font-size:14px; margin-top:0px;'>
Developed by: <b>Sairaj, Sahil, Harshini</b> | Guided by: <b>Mrs. M. Aruna</b>
</p><br>
""", unsafe_allow_html=True)

# --- 2. LOAD MODELS & DATA ---
@st.cache_resource
def load_fast_models():
    model = joblib.load('xgboost_fraud_model.pkl')
    encoders = joblib.load('categorical_encoders.pkl') 
    feature_cols = joblib.load('model_features.pkl')
    scaler = joblib.load('scaler.pkl')
    iso_forest = joblib.load('iso_forest.pkl')
    return model, encoders, feature_cols, scaler, iso_forest

@st.cache_data
def load_fast_data():
    df = pd.read_csv('engineered_enterprise_features.csv')
    return df.sample(20000, random_state=42) 

model, encoders, feature_cols, scaler, iso_forest = load_fast_models()
historical_df = load_fast_data()

mean_pat_cent = historical_df['Physician_Centrality'].mean()
mean_hosp_cent = historical_df['Hospital_Centrality'].mean()

if 'pending_triage' not in st.session_state: st.session_state.pending_triage = [] 
if 'investigator_live_queue' not in st.session_state: st.session_state.investigator_live_queue = [] 
if 'hospital_notifications' not in st.session_state: st.session_state.hospital_notifications = []
if 'submitted_signatures' not in st.session_state: st.session_state.submitted_signatures = set() 

def evaluate_claim(claim_dict):
    new_df = pd.DataFrame([claim_dict])
    
    anomaly_features = new_df[['Total_Claim_Amount', 'Pre_Hospitalization_Expense_Amount', 'Inpatient_Hospitalization_Expense_Amount', 'Post_Hospitalization_Expense_Amount', 'Number_of_Bills_Submitted', 'Length_of_Stay_Days']].fillna(0)
    iso_pred = iso_forest.predict(anomaly_features)[0]
    iso_raw = iso_forest.decision_function(anomaly_features)[0]
    
    claim_dict['Financial_Anomaly_Score'] = iso_pred
    claim_dict['Financial_Anomaly_Raw'] = iso_raw
    new_df['Financial_Anomaly_Score'] = iso_pred
    new_df['Financial_Anomaly_Raw'] = iso_raw
    
    for col, le in encoders.items():
        known = list(le.classes_)
        val = new_df[col].iloc[0]
        new_df[col] = le.transform([val if val in known else known[0]])
        
    X_scaled = pd.DataFrame(scaler.transform(new_df[feature_cols]), columns=feature_cols)
    prob = model.predict_proba(X_scaled)[0][1]
    
    return prob, claim_dict, X_scaled

# --- 3. NAVIGATION ---
st.sidebar.markdown("<h2 style='text-align:center; font-weight:700; letter-spacing:1px; color:white;'>Claims Suite</h2>", unsafe_allow_html=True)

# EXACT STRING MATCHING FOR ROUTING
menu_options = ["1. Hospital Portal", "2. Claim Evaluation Engine", "3. Investigator Dashboard"]
role = st.sidebar.radio("", menu_options)

st.sidebar.markdown("<br><br><br><br><br><br><center><small style='color:#a0aec0;'>System Status: Online</small></center>", unsafe_allow_html=True)

# ==========================================
# PORTAL 1: HOSPITAL / PROVIDER 
# ==========================================
if role == "1. Hospital Portal":
    st.markdown("<h3>Hospital Submission Gateway</h3>", unsafe_allow_html=True)
    tab_submit, tab_status = st.tabs(["Submit New Claim", "Track Claim Status"])
    
    with tab_submit:
        st.write("Download the standardized claim form template, fill it out, and transmit it directly to the payer.")
        
        col_dl, col_space = st.columns([1, 2])
        template_text = "CLAIMSENSE AI E-CLAIM FORM\n\nPatient_Name: \nAge: \nGender: \nHospital_Name: \nHospital_Network_Status: \nPhysician_Name: \nDiagnosis: \nProcedure: \nAdmission_Date (DD-MM-YYYY): \nDischarge_Date (DD-MM-YYYY): \nNumber_of_Bills: \nPre_Expense: \nInpatient_Expense: \nPost_Expense: \nTotal_Claim_Amount: \n"
        
        with col_dl:
            if os.path.exists("cs e-form.docx"):
                with open("cs e-form.docx", "rb") as f: st.download_button(label="Download Claim Form (Word)", data=f.read(), file_name="ClaimSense_E-Claim_Form.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            else:
                st.download_button(label="Download Claim Form (Word)", data=template_text, file_name="ClaimSense_E-Claim_Template.txt")
                
        st.write("")
        uploaded_file = st.file_uploader("Upload Completed Form (PDF)", type=['pdf'], key="provider_upload")
        
        if uploaded_file is not None:
            extracted_data = {
                "Patient_Name": "Unknown", "Hospital_Name": "Unknown", "Attending_Physician": "Unknown",
                "Diagnosis": "Unknown", "Pre_Hosp": 0, "Inpatient": 0, "Post_Hosp": 0, "Stay_Days": 1, "Bills": 1
            }
            try:
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                text = "".join([page.extract_text() for page in pdf_reader.pages])
                
                def clean_text(match): return match.group(1).replace('_', '').strip() if match else "Unknown"
                def clean_num(match):
                    if match:
                        val = re.sub(r'[_,\s₹Rs\.]', '', match.group(1))
                        if val: return int(val)
                    return 0

                extracted_data["Patient_Name"] = clean_text(re.search(r'Patient_Name:\s*(.*?)(?=\s*Age:|\n|$)', text, re.IGNORECASE))
                extracted_data["Hospital_Name"] = clean_text(re.search(r'Hospital_Name:\s*(.*?)(?=\s*Hospital_Network_Status:|\n|$)', text, re.IGNORECASE))
                extracted_data["Attending_Physician"] = clean_text(re.search(r'Physician_Name:\s*(.*?)(?=\s*Diagnosis:|\n|$)', text, re.IGNORECASE))
                extracted_data["Diagnosis"] = clean_text(re.search(r'Diagnosis:\s*(.*?)(?=\s*Procedure:|\n|$)', text, re.IGNORECASE))
                extracted_data["Bills"] = clean_num(re.search(r'Number_of_Bills:\s*([^\n]+)', text, re.IGNORECASE))
                extracted_data["Pre_Hosp"] = clean_num(re.search(r'Pre_Expense:\s*[^\d]*([\d,]+)', text, re.IGNORECASE))
                extracted_data["Inpatient"] = clean_num(re.search(r'Inpatient_Expense:\s*[^\d]*([\d,]+)', text, re.IGNORECASE))
                extracted_data["Post_Hosp"] = clean_num(re.search(r'Post_Expense:\s*[^\d]*([\d,]+)', text, re.IGNORECASE))
                
                admit_match, disc_match = re.search(r'Admission_Date.*?:\s*(.*)', text, re.IGNORECASE), re.search(r'Discharge_Date.*?:\s*(.*)', text, re.IGNORECASE)
                if admit_match and disc_match:
                    try:
                        d1 = pd.to_datetime(re.search(r'(\d{2}-\d{2}-\d{4})', admit_match.group(1)).group(1), format='%d-%m-%Y')
                        d2 = pd.to_datetime(re.search(r'(\d{2}-\d{2}-\d{4})', disc_match.group(1)).group(1), format='%d-%m-%Y')
                        extracted_data["Stay_Days"] = max(1, (d2 - d1).days)
                    except: pass
            except: pass

            c1, c2, c3 = st.columns(3)
            c1.text_input("Patient", value=extracted_data["Patient_Name"], disabled=True)
            c2.text_input("Hospital", value=extracted_data["Hospital_Name"], disabled=True)
            total_claim = extracted_data["Pre_Hosp"] + extracted_data["Inpatient"] + extracted_data["Post_Hosp"]
            c3.text_input("Total Claim", value=f'₹ {total_claim:,}', disabled=True)
            
            claim_signature = f"{extracted_data['Patient_Name']}_{total_claim}_{extracted_data['Stay_Days']}"
            
            if claim_signature in st.session_state.submitted_signatures:
                st.warning("This exact claim document has already been submitted and is currently under review.")
            else:
                if st.button("Transmit Claim to Payer"):
                    st.session_state.submitted_signatures.add(claim_signature)
                    extracted_data['Claim_Reference_Number'] = f"LIVE-CLM-{np.random.randint(10000, 99999)}"
                    st.session_state.pending_triage.append(extracted_data)
                    
                    st.session_state.hospital_notifications.insert(0, {
                        'Claim Reference': extracted_data['Claim_Reference_Number'],
                        'Patient Name': extracted_data["Patient_Name"],
                        'Total Amount': f"₹ {total_claim:,}",
                        'Status': "Pending (AI Evaluation)",
                        'Last Updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    st.success("Claim successfully transmitted.")
                    time.sleep(2) 
                    st.rerun()
                    
    with tab_status:
        if len(st.session_state.hospital_notifications) == 0:
            st.info("No recent claims submitted.")
        else:
            status_df = pd.DataFrame(st.session_state.hospital_notifications)
            def color_status(val):
                color = ''
                if 'Approved' in val: color = '#28a745'
                elif 'Rejected' in val: color = '#dc3545'
                elif 'Pending' in val: color = '#f39c12'
                elif 'Investigator' in val: color = '#e74c3c'
                return f'color: {color}; font-weight: bold;'
            st.dataframe(status_df.style.map(color_status, subset=['Status']), use_container_width=True)

# ==========================================
# PORTAL 2: AI CLAIM EVALUATION ENGINE
# ==========================================
elif role == "2. Claim Evaluation Engine":
    st.markdown("<h3>AI Claim Evaluation & Risk Assessment</h3>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Live Intake Queue", "Batch Processing (CSV)"])
    
    with tab1:
        if len(st.session_state.pending_triage) == 0:
            st.info("No pending claims in the queue.")
        else:
            pending_ids = [c['Claim_Reference_Number'] for c in st.session_state.pending_triage]
            selected_triage_id = st.selectbox("Select Claim from Intake Queue:", pending_ids)
            selected_claim = next(c for c in st.session_state.pending_triage if c['Claim_Reference_Number'] == selected_triage_id)
            st.write(f"**Patient:** {selected_claim['Patient_Name']} | **Doctor:** {selected_claim['Attending_Physician']}")
            
            if st.button("Initiate AI Risk Assessment"):
                with st.spinner("Analyzing network patterns and calculating risk score..."):
                    total_claim = selected_claim["Pre_Hosp"] + selected_claim["Inpatient"] + selected_claim["Post_Hosp"]
                    
                    doc_name = selected_claim["Attending_Physician"]
                    doc_history = historical_df[historical_df['Attending_Physician_Name'] == doc_name]
                    actual_visits = len(doc_history) + 1
                    actual_centrality = doc_history['Physician_Centrality'].iloc[0] if not doc_history.empty else mean_pat_cent
                    
                    claim_record = {
                        'Claim_Reference_Number': selected_claim['Claim_Reference_Number'],
                        'Insured_Patient_Full_Name': selected_claim["Patient_Name"],
                        'Attending_Physician_Name': doc_name,
                        'Hospital_Facility_Name': selected_claim["Hospital_Name"],
                        'Primary_Diagnosis': selected_claim["Diagnosis"], 'Procedure_Performed': 'General Ward', 
                        'Total_Claim_Amount': total_claim, 'Pre_Hospitalization_Expense_Amount': selected_claim["Pre_Hosp"],
                        'Inpatient_Hospitalization_Expense_Amount': selected_claim["Inpatient"], 'Post_Hospitalization_Expense_Amount': selected_claim["Post_Hosp"],
                        'Number_of_Bills_Submitted': selected_claim["Bills"], 'Hospital_Network_Status': 'In-Network',
                        'Length_of_Stay_Days': selected_claim["Stay_Days"], 
                        'Physician_Centrality': actual_centrality, 
                        'Hospital_Centrality': mean_hosp_cent,
                        'Patient_Physician_Visits': actual_visits, 
                    }
                    
                    prob, processed_claim, x_scaled = evaluate_claim(claim_record)
                    processed_claim['X_Scaled'] = x_scaled.to_dict('records')[0] 
                    
                    st.session_state.pending_triage =[c for c in st.session_state.pending_triage if c['Claim_Reference_Number'] != selected_triage_id]
                    
                    for note in st.session_state.hospital_notifications:
                        if note['Claim Reference'] == selected_claim['Claim_Reference_Number']:
                            note['Status'] = "Suspended (Sent to Investigator)" if prob > 0.5 else "Approved (Payment Initiated)"
                            note['Last Updated'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            break
                    
                    if prob > 0.5:
                        st.error(f"High Risk Detected ({prob*100:.1f}%). Claim locked and routed to Investigator.")
                        st.session_state.investigator_live_queue.insert(0, processed_claim)
                    else:
                        st.success(f"Evaluation Complete: Low Risk ({prob*100:.1f}%). Claim approved.")
                    time.sleep(3) 
                    st.rerun()

    with tab2:
        sample_csv = historical_df.head(5).to_csv(index=False).encode('utf-8')
        st.download_button("Download Batch Template (CSV)", data=sample_csv, file_name="batch_claims_template.csv", mime="text/csv")
        
        bulk_file = st.file_uploader("Upload Bulk Claims (CSV)", type=['csv'], key="bulk_upload")
        if bulk_file is not None:
            with st.spinner("Processing Bulk Batch using AI Engine..."):
                bulk_df = pd.read_csv(bulk_file)
                
                display_records = []
                for idx, row in bulk_df.iterrows():
                    try:
                        d1 = pd.to_datetime(row['Admission_Date'], format='%d-%m-%Y', errors='coerce')
                        d2 = pd.to_datetime(row['Discharge_Date'], format='%d-%m-%Y', errors='coerce')
                        stay_days = max(1, (d2 - d1).days) if pd.notnull(d1) and pd.notnull(d2) else 1
                    except: stay_days = 1
                        
                    total_claim = float(row.get('Total_Claim_Amount', 0))
                    bills = int(row.get('Number_of_Bills', 1))
                    doc_name = str(row.get('Physician_Name', 'Unknown'))
                    
                    doc_history = historical_df[historical_df['Attending_Physician_Name'] == doc_name]
                    actual_visits = len(doc_history) + 1
                    actual_centrality = doc_history['Physician_Centrality'].iloc[0] if not doc_history.empty else mean_pat_cent
                    
                    claim_record = {
                        'Claim_Reference_Number': row.get('Claim_Reference_Number', f"BATCH-CLM-{np.random.randint(10000, 99999)}"),
                        'Insured_Patient_Full_Name': str(row.get('Patient_Name', 'Unknown')),
                        'Attending_Physician_Name': doc_name,
                        'Hospital_Facility_Name': str(row.get('Hospital_Name', 'Unknown')),
                        'Primary_Diagnosis': str(row.get('Diagnosis', 'Unknown')), 'Procedure_Performed': 'General Ward', 
                        'Total_Claim_Amount': total_claim, 'Pre_Hospitalization_Expense_Amount': float(row.get('Pre_Expense', 0)),
                        'Inpatient_Hospitalization_Expense_Amount': float(row.get('Inpatient_Expense', 0)), 'Post_Hospitalization_Expense_Amount': float(row.get('Post_Expense', 0)),
                        'Number_of_Bills_Submitted': bills, 'Hospital_Network_Status': str(row.get('Hospital_Network_Status', 'In-Network')),
                        'Length_of_Stay_Days': stay_days, 'Physician_Centrality': actual_centrality, 
                        'Hospital_Centrality': mean_hosp_cent, 'Patient_Physician_Visits': actual_visits, 
                    }
                    
                    prob, processed_claim, x_scaled = evaluate_claim(claim_record)
                    processed_claim['X_Scaled'] = x_scaled.to_dict('records')[0] 
                    
                    risk_label = 'High Risk (Investigate)' if prob > 0.5 else 'Approved'
                    display_records.append({
                        'Claim_Reference_Number': claim_record['Claim_Reference_Number'],
                        'Patient_Name': claim_record['Insured_Patient_Full_Name'],
                        'Hospital_Name': claim_record['Hospital_Facility_Name'],
                        'Total_Claim_Amount': total_claim,
                        'Fraud_Probability': f"{(prob * 100):.2f}%",
                        'AI_Risk_Level': risk_label
                    })
                    
                    if prob > 0.5:
                        existing_ids = [c['Claim_Reference_Number'] for c in st.session_state.investigator_live_queue]
                        if processed_claim['Claim_Reference_Number'] not in existing_ids:
                            st.session_state.investigator_live_queue.insert(0, processed_claim)
                
                st.success(f"Successfully processed {len(bulk_df)} claims.")
                display_df = pd.DataFrame(display_records)
                
                def highlight_risk(row):
                    if 'High Risk' in row['AI_Risk_Level']: return['background-color: #ffebee; color: #cc0000; font-weight: bold;'] * len(row)
                    return [''] * len(row)
                
                st.dataframe(display_df.style.apply(highlight_risk, axis=1), use_container_width=True)

# ==========================================
# PORTAL 3: INVESTIGATOR DASHBOARD
# ==========================================
elif role == "3. Investigator Dashboard":
    st.markdown("<h3>Advanced Analytics Dashboard</h3>", unsafe_allow_html=True)
    
    if len(st.session_state.investigator_live_queue) == 0:
        st.info("Queue is empty. No high-risk claims found.")
    else:
        live_queue_df = pd.DataFrame(st.session_state.investigator_live_queue)
        fraud_queue_ids = live_queue_df['Claim_Reference_Number'].tolist()
        
        selected_claim = st.selectbox("Select Flagged Claim from Live Queue:", fraud_queue_ids)
        
        if selected_claim:
            claim_data = live_queue_df[live_queue_df['Claim_Reference_Number'] == selected_claim].iloc[0]
            
            st.markdown(f"**Status:** <span style='background-color:#dc3545; color:white; padding:4px 8px; border-radius:4px; font-size:12px;'>Pending Investigation</span>", unsafe_allow_html=True)
            st.write(f"**Patient:** {claim_data['Insured_Patient_Full_Name']} | **Doctor:** {claim_data['Attending_Physician_Name']} | **Hospital:** {claim_data['Hospital_Facility_Name']}")
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Claimed", f"₹{float(claim_data['Total_Claim_Amount']):,.0f}") 
            c2.metric("Length of Stay", f"{int(claim_data['Length_of_Stay_Days'])} Days")
            c3.metric("Doctor-Patient Visits", int(claim_data['Patient_Physician_Visits']))
            c4.metric("Financial Anomaly", "Detected" if claim_data['Financial_Anomaly_Score'] == -1 else "Normal")
            
            input_scaled = pd.DataFrame([claim_data['X_Scaled']])
            
            st.write("<br>", unsafe_allow_html=True)
            
            col_graph, col_shap = st.columns(2)
            with col_graph:
                st.markdown("#### Suspected Collusion Network")
                physician_name = claim_data['Attending_Physician_Name']
                local_df = historical_df[historical_df['Attending_Physician_Name'] == physician_name].copy()
                
                live_edge = pd.DataFrame([{'Attending_Physician_Name': physician_name, 'Insured_Patient_Full_Name': claim_data['Insured_Patient_Full_Name']}])
                local_df = pd.concat([local_df, live_edge])
                G = nx.from_pandas_edgelist(local_df, 'Attending_Physician_Name', 'Insured_Patient_Full_Name')
                
                fig_net, ax_net = plt.subplots(figsize=(6, 5))
                fig_net.patch.set_alpha(0) ; ax_net.set_alpha(0)
                node_colors =['#e74c3c' if n == physician_name else '#3498db' for n in G.nodes()]
                node_sizes =[600 if n == physician_name else 60 for n in G.nodes()]
                labels = {n: (f"Dr: {n}" if n == physician_name else "") for n in G.nodes()}
                
                nx.draw(G, nx.spring_layout(G, seed=42), with_labels=True, labels=labels, font_size=10, font_weight='bold', font_color='#0a192f', node_color=node_colors, node_size=node_sizes, edge_color='#cccccc', ax=ax_net)
                st.pyplot(fig_net)
                
                if G.number_of_nodes() > 3:
                    st.info("Graph Analysis: A dense web indicates rapid billing across multiple patients, suggesting an organized network.")
                else:
                    st.info("Graph Analysis: This doctor's network appears normal. The fraud flag is primarily driven by abnormal financial calculations.")

            with col_shap:
                st.markdown("#### Top Risk Indicators")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer(input_scaled)
                
                shap_df = pd.DataFrame({'Feature': [f.replace('_', ' ') for f in feature_cols], 'Impact': shap_values[0].values})
                red_flags = shap_df[shap_df['Impact'] > 0].sort_values(by='Impact', ascending=False)
                
                shap_df['Abs_Impact'] = shap_df['Impact'].abs()
                shap_df = shap_df.sort_values(by='Abs_Impact', ascending=True).tail(5)
                
                fig_bar, ax_bar = plt.subplots(figsize=(6, 5))
                fig_bar.patch.set_alpha(0); ax_bar.set_alpha(0)
                colors =['#e74c3c' if val > 0 else '#2ecc71' for val in shap_df['Impact']]
                ax_bar.barh(shap_df['Feature'], shap_df['Abs_Impact'], color=colors)
                ax_bar.set_xlabel('Risk Contribution Level', color='#0a192f', fontweight='bold')
                ax_bar.spines['top'].set_visible(False); ax_bar.spines['right'].set_visible(False)
                st.pyplot(fig_bar)
                
                if len(red_flags) > 0:
                    top_feature = red_flags.iloc[0]['Feature']
                    reasons = {
                        'Inpatient Hospitalization Expense Amount': "Inpatient charges are severely inflated for this diagnosis.",
                        'Length of Stay Days': "Length of Stay does not align with the billed amount.",
                        'Patient Physician Visits': "Suspiciously high number of billing interactions.",
                        'Number of Bills Submitted': "Unusually high number of bills submitted for a single treatment."
                    }
                    primary_reason = reasons.get(top_feature, f"{top_feature} deviates significantly from normal patterns.")
                    st.warning(f"AI Summary: Flagged primarily because {primary_reason}")
                else:
                    st.warning("AI Summary: The combination of these features strongly indicates anomalous behavior.")
                
            st.markdown("### Final Decision")
            c_btn1, c_btn2, c_btn3 = st.columns([1,1,2])
            
            with c_btn1: 
                if st.button("Reject Claim"):
                    for note in st.session_state.hospital_notifications:
                        if note['Claim Reference'] == selected_claim:
                            note['Status'] = "Rejected (Fraud Detected)"
                            note['Last Updated'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.success("Claim Rejected. Notification dispatched.")
                    time.sleep(2) 
                    st.session_state.investigator_live_queue =[c for c in st.session_state.investigator_live_queue if c['Claim_Reference_Number'] != selected_claim]
                    st.rerun()
            with c_btn2: 
                if st.button("Approve Claim"):
                    for note in st.session_state.hospital_notifications:
                        if note['Claim Reference'] == selected_claim:
                            note['Status'] = "Approved (Manual Override)"
                            note['Last Updated'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.success("Claim Approved. Payment release dispatched.")
                    time.sleep(2) 
                    st.session_state.investigator_live_queue =[c for c in st.session_state.investigator_live_queue if c['Claim_Reference_Number'] != selected_claim]
                    st.rerun()
                    