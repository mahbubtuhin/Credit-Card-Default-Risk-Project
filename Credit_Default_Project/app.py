import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go

# 1. Page Configuration
st.set_page_config(page_title="AI Credit Risk Analyzer", page_icon="🏦", layout="wide", initial_sidebar_state="collapsed")

# 2. Premium Dark Theme & Ultra Compact CSS
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); color: #e2e8f0; }
    
    /* Highly Compact Padding */
    div[data-testid="stVerticalBlock"] > div {
        background: rgba(30, 41, 59, 0.6); backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1); padding: 8px 12px;
        border-radius: 10px; box-shadow: 0 4px 10px 0 rgba(0, 0, 0, 0.2); margin-bottom: 5px;
    }
    
    h1, h2, h3 { color: #38bdf8 !important; font-family: 'Helvetica Neue', sans-serif; font-weight: 600; margin-bottom: 2px; }
    p, label, .stMarkdown { color: #cbd5e1 !important; font-size: 12px !important; }
    
    /* Smaller Inputs */
    .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div {
        background-color: #1e293b !important; color: #f8fafc !important;
        border: 1px solid #334155 !important; border-radius: 6px !important;
        padding: 2px 5px !important; min-height: 28px !important; font-size: 13px !important;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #2563eb 0%, #7c3aed 100%); color: white;
        border-radius: 8px; padding: 4px 15px; font-weight: bold; width: 100%;
        border: none; transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4);
        height: 38px; margin-top: 5px;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(37, 99, 235, 0.6); color: white; }
    
    hr { border-color: rgba(255, 255, 255, 0.1); margin: 5px 0; }
    
    /* IMPRESSIVE CENTERED HEADER WITH NEON GLOW */
    .custom-header {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.9) 100%);
        padding: 25px 20px;
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, 0.5);
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.2), inset 0 0 15px rgba(56, 189, 248, 0.1);
        margin-bottom: 15px;
        text-align: center;
    }
    
    .header-title {
        font-size: 42px;
        font-weight: 900;
        margin: 0;
        letter-spacing: 2px;
        text-transform: uppercase;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 15px rgba(56, 189, 248, 0.5);
        font-family: 'Helvetica Neue', sans-serif;
    }
    
    .header-stats {
        font-size: 14px;
        color: #94a3b8;
        margin-top: 8px;
        margin-bottom: 0;
        font-weight: 500;
        letter-spacing: 0.5px;
    }
    
    /* Inline Button Layout */
    .inline-btn-container { display: flex; align-items: center; gap: 10px; margin-bottom: 5px;}
    </style>
    """, unsafe_allow_html=True)

# 3. Initialize Session State
if 'page' not in st.session_state:
    st.session_state.page = 'input'
if 'input_data' not in st.session_state:
    st.session_state.input_data = None

# 4. Load Models
@st.cache_resource
def load_assets():
    try:
        with open('models/preprocessor.pkl', 'rb') as f: preprocessor = pickle.load(f)
        with open('models/logistic_model_smote.pkl', 'rb') as f: model = pickle.load(f)
        with open('models/best_threshold.pkl', 'rb') as f: threshold = pickle.load(f)
        return preprocessor, model, threshold
    except Exception as e:
        return None, None, None

preprocessor, model, threshold = load_assets()
if preprocessor is None:
    st.error("Error loading models. Ensure the 'models' folder exists.")
    st.stop()

# 5. Centered Big Header
st.markdown("""
    <div class='custom-header'>
        <p class='header-title'>🏦 AI Credit Risk Analyzer</p>
        <p class='header-stats'>Model Trained on 18,000 records | Tested on 6,000 records</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# TABS: Single Prediction vs Batch Upload
# ==========================================
tab1, tab2 = st.tabs(["👤 Single Client Prediction", "📁 Batch CSV Upload"])

# ==========================================
# TAB 1: SINGLE PREDICTION
# ==========================================
with tab1:
    if st.session_state.page == 'input':
        
        # --- TOP INLINE BUTTON ---
        st.markdown("<div class='inline-btn-container'>", unsafe_allow_html=True)
        b_col1, b_col2 = st.columns([1, 4])
        with b_col1:
            analyze_clicked = st.button("🔍 Analyze Risk Profile", key="analyze_top")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # --- INPUT COLUMNS ---
        col1, col2, col3, col4 = st.columns(4, gap="small")
        
        with col1:
            st.markdown("### 👤 Profile")
            limit_bal = st.number_input("Credit Limit ($)", min_value=10000, max_value=1000000, value=50000, step=10000)
            sex_input = st.selectbox("Gender", ["Male", "Female"])
            sex = 1 if sex_input == "Male" else 2
            edu_input = st.selectbox("Education", ["Graduate School", "University", "High School", "Others"])
            education = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}[edu_input]
            mar_input = st.selectbox("Marital Status", ["Married", "Single", "Others"])
            marriage = {"Married": 1, "Single": 2, "Others": 3}[mar_input]
            age = st.number_input("Age", min_value=18, max_value=80, value=30)

        with col2:
            st.markdown("### 📊 Status")
            status_options = {
                -1: "-1: Paid Duly", 0: "0: Revolving Credit", 1: "1: 1 Month Delay", 
                 2: "2: 2 Months Delay", 3: "3: 3 Months Delay", 4: "4: 4+ Months Delay"
            }
            pay_0 = st.selectbox("Sept Status", options=list(status_options.keys()), format_func=lambda x: status_options[x])
            pay_2 = st.selectbox("Aug Status", options=list(status_options.keys()), format_func=lambda x: status_options[x])
            pay_3 = st.selectbox("Jul Status", options=list(status_options.keys()), format_func=lambda x: status_options[x])

        with col3:
            st.markdown("### 💵 Payments")
            pay_amt1 = st.number_input("Sept Payment", min_value=0, value=1000, step=500)
            pay_amt2 = st.number_input("Aug Payment", min_value=0, value=1000, step=500)
            pay_amt3 = st.number_input("Jul Payment", min_value=0, value=1000, step=500)

        with col4:
            st.markdown("### 🧾 Bills")
            bill_amt1 = st.number_input("Sept Bill", min_value=0, value=10000, step=500)
            bill_amt2 = st.number_input("Aug Bill", min_value=0, value=10000, step=500)
            bill_amt3 = st.number_input("Jul Bill", min_value=0, value=10000, step=500)

        # --- LOGIC IF BUTTON CLICKED ---
        if analyze_clicked:
            st.session_state.input_data = {
                'LIMIT_BAL': limit_bal, 'SEX': sex, 'EDUCATION': education, 'MARRIAGE': marriage, 'AGE': age,
                'PAY_0': pay_0, 'PAY_2': pay_2, 'PAY_3': pay_3, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0, 
                'BILL_AMT1': bill_amt1, 'BILL_AMT2': bill_amt2, 'BILL_AMT3': bill_amt3, 'BILL_AMT4': 0, 'BILL_AMT5': 0, 'BILL_AMT6': 0, 
                'PAY_AMT1': pay_amt1, 'PAY_AMT2': pay_amt2, 'PAY_AMT3': pay_amt3, 'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0
            }
            st.session_state.page = 'result'
            st.rerun()

    elif st.session_state.page == 'result':
        input_data = st.session_state.input_data
        input_df = pd.DataFrame([input_data])
        input_processed = preprocessor.transform(input_df)
        probability = model.predict_proba(input_processed)[0][1]
        
        col_back, col_empty = st.columns([1, 4])
        with col_back:
            if st.button("⬅️ Back to Form", use_container_width=True):
                st.session_state.page = 'input'
                st.rerun()
                
        st.markdown("<h2 style='text-align: center; color: #38bdf8;'>📈 Risk Assessment Result</h2>", unsafe_allow_html=True)
        
        user_threshold = st.slider("⚙️ Adjust Decision Threshold (Lower = More Sensitive)", min_value=0.1, max_value=0.9, value=0.4, step=0.05)
        prediction = (probability >= user_threshold).astype(int)
        
        res_col1, res_col2, res_col3 = st.columns([1, 1, 1.5])
        with res_col1:
            if prediction == 1:
                st.error("🚨 **HIGH RISK**")
                st.write("Likely to default next month.")
            else:
                st.success("✅ **LOW RISK**")
                st.write("Unlikely to default next month.")
        with res_col2:
            st.metric(label="Default Probability", value=f"{probability*100:.1f}%")
            st.caption(f"Model Decision: {'Default (1)' if prediction == 1 else 'Non-Default (0)'}")
        with res_col3:
            fig = go.Figure(go.Indicator(
                mode = "gauge+number", value = probability * 100,
                domain = {'x': [0, 1], 'y': [0, 1]}, number = {'font': {'color': '#e2e8f0', 'size': 30}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#cbd5e1"},
                    'bar': {'color': "#38bdf8"}, 'bgcolor': "rgba(0,0,0,0)",
                    'borderwidth': 2, 'bordercolor': "#334155",
                    'steps': [{'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.3)'},
                              {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.3)'},
                              {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.3)'}],
                    'threshold': {'line': {'color': "#ef4444", 'width': 4}, 'thickness': 0.75, 'value': user_threshold * 100}
                }
            ))
            fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': "#e2e8f0"})
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown("### 📝 Exact Reasons for this Prediction")
        
        reasons = []
        pay_0_val = input_data['PAY_0']
        
        if pay_0_val >= 3:
            reasons.append(f"🔴 **Critical Delay:** The applicant is {pay_0_val} months late on their most recent payment.")
        elif pay_0_val == 2:
            reasons.append("🟠 **Significant Delay:** The applicant is 2 months late on their most recent payment.")
        elif pay_0_val == 1:
            reasons.append("🟠 **Recent Delay:** The applicant was 1 month late on their most recent payment.")
        elif pay_0_val == 0:
            reasons.append("🟡 **Minimum Payment:** The applicant only paid the minimum amount due recently (Revolving Credit).")
        else:
            reasons.append("🟢 **On-Time Payment:** The applicant paid their recent bill in full and on time.")

        bill1 = input_data['BILL_AMT1']
        paid1 = input_data['PAY_AMT1']
        
        if bill1 > 0:
            ratio = paid1 / bill1
            if paid1 == 0:
                reasons.append(f"🔴 **No Payment:** The applicant made $0 in payments towards the recent bill of ${bill1:,}.")
            elif ratio < 0.25:
                reasons.append(f"🔴 **Severe Underpayment:** The applicant paid only {ratio*100:.1f}% (${paid1:,}) of the recent bill (${bill1:,}).")
            elif ratio < 0.5:
                reasons.append(f"🟠 **Partial Payment:** The applicant paid less than half ({ratio*100:.1f}%) of the recent bill.")
            elif ratio < 1.0:
                reasons.append(f"🟡 **Incomplete Payment:** The applicant paid {ratio*100:.1f}% of the recent bill.")
            else:
                reasons.append(f"🟢 **Healthy Payment:** The applicant paid {ratio*100:.1f}% (or more) of the recent bill, clearing their balance.")
        else:
            reasons.append("⚪ **No Bill:** The applicant had no bill amount for September.")

        limit = input_data['LIMIT_BAL']
        if limit > 0 and bill1 > 0:
            utilization = bill1 / limit
            if utilization > 0.9:
                reasons.append(f"🔴 **Maxed Out Credit:** The recent bill uses {utilization*100:.1f}% of their total credit limit (${limit:,}). This is extremely high risk.")
            elif utilization > 0.7:
                reasons.append(f"🟠 **High Utilization:** The recent bill uses {utilization*100:.1f}% of their credit limit.")
            elif utilization > 0.4:
                reasons.append(f"🟡 **Moderate Utilization:** The recent bill uses {utilization*100:.1f}% of their credit limit.")
            else:
                reasons.append(f"🟢 **Low Utilization:** The applicant is using only {utilization*100:.1f}% of their credit limit.")
        elif limit > 0:
            reasons.append("🟢 **Zero Utilization:** The applicant has no pending bill against their credit limit.")

        if prediction == 1:
            reasons.append(f"🚨 **Conclusion:** Because the risk probability ({probability*100:.1f}%) is higher than your threshold ({user_threshold*100:.0f}%), the model classifies this applicant as **HIGH RISK**.")
        else:
            reasons.append(f"✅ **Conclusion:** Because the risk probability ({probability*100:.1f}%) is lower than your threshold ({user_threshold*100:.0f}%), the model classifies this applicant as **LOW RISK**.")

        for reason in reasons:
            st.markdown(reason)

# ==========================================
# TAB 2: BATCH CSV UPLOAD
# ==========================================
with tab2:
    st.markdown("### 📁 Upload a CSV file to predict multiple clients at once")
    st.info("Note: Upload your CSV. The system will automatically clean and map the columns.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            batch_df.columns = batch_df.columns.str.strip()
            
            cols_to_drop = ['ID', 'id', 'Unnamed: 0', 'default payment next month', 'default']
            for col in cols_to_drop:
                if col in batch_df.columns:
                    batch_df = batch_df.drop(columns=[col])
            
            rename_dict = {
                'X1': 'LIMIT_BAL', 'X2': 'SEX', 'X3': 'EDUCATION', 'X4': 'MARRIAGE', 'X5': 'AGE',
                'X6': 'PAY_0', 'X7': 'PAY_2', 'X8': 'PAY_3', 'X9': 'PAY_4', 'X10': 'PAY_5', 'X11': 'PAY_6',
                'X12': 'BILL_AMT1', 'X13': 'BILL_AMT2', 'X14': 'BILL_AMT3', 'X15': 'BILL_AMT4', 'X16': 'BILL_AMT5', 'X17': 'BILL_AMT6',
                'X18': 'PAY_AMT1', 'X19': 'PAY_AMT2', 'X20': 'PAY_AMT3', 'X21': 'PAY_AMT4', 'X22': 'PAY_AMT5', 'X23': 'PAY_AMT6'
            }
            batch_df = batch_df.rename(columns=rename_dict)

            if batch_df.shape[1] > 22:
                batch_df = batch_df.iloc[:, :22]
            
            if batch_df.shape[1] != 22:
                st.error(f"❌ Invalid file format! Found {batch_df.shape[1]} features after cleanup. Need exactly 22.")
                st.write("Columns found:", batch_df.columns.tolist())
            else:
                st.success("✅ File processed successfully! Generating predictions...")
                
                batch_processed = preprocessor.transform(batch_df)
                probabilities = model.predict_proba(batch_processed)[:, 1]
                predictions = (probabilities >= 0.6).astype(int)
                
                batch_df['Default_Probability'] = (probabilities * 100).round(2)
                batch_df['Prediction'] = predictions
                batch_df['Prediction'] = batch_df['Prediction'].map({0: '✅ Low Risk', 1: '🚨 High Risk'})
                
                st.markdown("### Prediction Results:")
                display_cols = []
                for c in ['LIMIT_BAL', 'AGE', 'PAY_0', 'Default_Probability', 'Prediction']:
                    if c in batch_df.columns:
                        display_cols.append(c)
                
                st.dataframe(batch_df[display_cols].head(100))
                
                csv_result = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download Full Results as CSV", data=csv_result, file_name="predicted_results.csv", mime="text/csv")
                
        except Exception as e:
            st.error(f"❌ Error processing the file. Details: {e}")