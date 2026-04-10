import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import pickle
import os
import datetime
import pandas as pd
from PIL import Image
import time

st.set_page_config(page_title="Bovine Diagnostic System", layout="wide", page_icon="🐄")

# Constants
CSV_MODEL_PATH = "csv_model.h5"
SCALER_PATH = "scaler.pkl"
VISION_MODEL_PATH = "vision_model.h5"
THRESHOLD = 0.65
LOG_FILE = "inference_history.csv"

# --- Utility Functions ---
@st.cache(allow_output_mutation=True)
def load_csv_model():
    if os.path.exists(CSV_MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = tf.keras.models.load_model(CSV_MODEL_PATH)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

@st.cache(allow_output_mutation=True)
def load_vision_model():
    # Cache invalidated to detect the newly generated CNN model
    if os.path.exists(VISION_MODEL_PATH):
        return tf.keras.models.load_model(VISION_MODEL_PATH)
    return None

def log_inference(prob, status, module):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame([{"Timestamp": timestamp, "Operational Module": module, "Diagnostic Score": f"{prob*100:.1f}%", "Final Status": status}])
    if not os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, index=False)
    else:
        df.to_csv(LOG_FILE, mode='a', header=False, index=False)

def make_gradcam_heatmap(img_array, model):
    base_model = model.layers[0]
    last_conv_layer_name = 'out_relu'
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    
    grad_model = tf.keras.models.Model(
        [base_model.inputs], 
        [last_conv_layer.output, base_model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, base_preds = grad_model(img_array)
        x = base_preds
        for layer in model.layers[1:]:
            x = layer(x)
        class_channel = x[:, 0]
        
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# --- Load Modules ---
csv_model, scaler = load_csv_model()
vision_model = load_vision_model()

def get_tabular_inputs():
    """Generates the UI for the 14 tabular variables"""
    with st.expander("📝 Enter the 14 Chemical & Physiological Parameters", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        months = col1.number_input("Months after calc.", value=2.0)
        prev = col2.number_input("Prev Mastitis Status (0/1)", value=0.0)
        temp = col3.number_input("Temperature", value=43.0)
        hardness = col4.number_input("Hardness", value=0.0)
        
        pain = col1.number_input("Pain", value=0.0)
        visibility = col2.number_input("Visibility Status", value=0.0)
        
        st.markdown("### Quarter Specifics (I & E)")
        q1, q2, q3, q4 = st.columns(4)
        iufl = q1.number_input("IUFL", value=151.0)
        eufl = q1.number_input("EUFL", value=181.0)
        iufr = q2.number_input("IUFR", value=151.0)
        eufr = q2.number_input("EUFR", value=182.0)
        iurl = q3.number_input("IURL", value=151.0)
        eurl = q3.number_input("EURL", value=181.0)
        iurr = q4.number_input("IURR", value=151.0)
        eurr = q4.number_input("EURR", value=183.0)
        
        return np.array([[months, prev, iufl, eufl, iufr, eufr, iurl, eurl, iurr, eurr, temp, hardness, pain, visibility]])

# --- Sidebar Navigation ---
st.sidebar.markdown("---")
with st.sidebar.expander("📱 Demo Configuration", expanded=True):
    FARMER_NUM = st.text_input("Target Farmer Phone No.", value="+918825991610")
st.sidebar.markdown("---")

st.sidebar.title("System Modules")
module_selection = st.sidebar.radio("Select Operational Architecture:", ("🏭 Milking Society", "🏡 Milking Barn"))


# ==========================================
# MODULE 1: MILKING SOCIETY (Tiered Approach)
# ==========================================
if module_selection == "🏭 Milking Society":
    st.title("🏭 Milking Society Dynamic Gateway")
    st.markdown("Tier-1 primary chemical screening. Flagging anomalous profiles for secondary verification.")
    
    input_features = get_tabular_inputs()

    if st.button("RUN TIER-1 SCREENING (MLP Model)", type="primary"):
        if csv_model is None:
            st.error("⚠️ `csv_model.h5` not found! Please run `python train.py` first.")
        else:
            scaled_input = scaler.transform(input_features)
            prediction_prob = csv_model.predict(scaled_input)[0][0]
            st.session_state['tabular_prob'] = prediction_prob

    # --- Evaluation Phase ---
    if 'tabular_prob' in st.session_state:
        prob = st.session_state['tabular_prob']
        st.markdown("---")
        res_col, metric_col = st.columns([2, 1])
        
        if prob < THRESHOLD:
            res_col.success("### Status: HEALTHY ✅")
            res_col.write("The chemical architecture detects no subclinical indicators. Milk transaction accepted automatically.")
            metric_col.metric(label="Infection Probability", value=f"{prob*100:.1f}%")
            st.session_state['trigger_vision'] = False
            log_inference(prob, "HEALTHY", "Milking Society")
            
        else:
            res_col.error("### 🚨 RED ALERT: SUSPICIOUS QUALITY")
            res_col.write("The Deep MLP model has detected chemical anomalies associated with infection.")
            metric_col.metric(label="Infection Probability", value=f"{prob*100:.1f}%", delta="Exceeds 65% Threshold", delta_color="inverse")
            st.session_state['trigger_vision'] = True

    # --- Secondary Verification Phase ---
    if st.session_state.get('trigger_vision', False):
        st.sidebar.error("🚨 TIER 1 WARNING TRIGGERED")
        st.sidebar.markdown("Chemical flags detected. Requesting immediate Image Upload from farmer/barn for Tier-2 Verification.")
        
        uploaded_image = st.sidebar.file_uploader("Upload Udder Target Image", type=["jpg", "png", "jpeg"])
        
        if uploaded_image is not None:
            if vision_model is None:
                st.sidebar.error("⚠️ `vision_model.h5` not found! Train CNN after organizing image data.")
            else:
                st.sidebar.success("Image received. Processing via CNN...")
                
                image = Image.open(uploaded_image).convert('RGB')
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized) / 255.0  
                img_batch = np.expand_dims(img_array, axis=0) 
                
                vision_prob = vision_model.predict(img_batch)[0][0]
                
                heatmap = make_gradcam_heatmap(img_batch, vision_model)
                heatmap = np.uint8(255 * heatmap)
                
                img_cv = np.array(image)
                heatmap_resized = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
                heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
                superimposed_img = cv2.addWeighted(img_cv, 0.6, heatmap_colored, 0.4, 0)
                
                st.markdown("---")
                st.subheader("Tier 2: Visual Classification & Grad-CAM Spatial Verification")
                v_col1, v_col2 = st.columns(2)
                v_col1.image(image, caption="Original Farmer Upload", use_column_width=True)
                v_col2.image(superimposed_img, caption="Grad-CAM Spatial Heatmap", use_column_width=True)
                
                st.markdown("### 📋 Final Intelligent Report")
                if vision_prob > 0.5:
                    st.error(f"**Final Fusion Status:** CRITICAL MASTITIS CONFIRMED.")
                    st.write("The CNN specifically localized the inflammation (see heatmap). Segregate animal and begin treatment.")
                    log_inference(vision_prob, "CRITICAL MASTITIS CONFIRMED", "Tier-2 Vision Gateway")
                    
                    if st.button("📱 Dispatch REAL SMS Alert to Farmer", type="primary"):
                        with st.spinner("Sending Real SMS via Twilio (Demo Mode)..."):
                            try:
                                from twilio.rest import Client
                                account_sid = '[TwilioAccountSID]' # <-- YOU MUST REPLACE THIS WITH YOUR REAL ACCOUNT SID IN app.py!
                                auth_token = '[AuthToken]' # <-- YOU MUST REPLACE THIS WITH YOUR REAL TOKEN IN app.py!
                                messaging_service_sid = '[TwilioMessagingSID]'
                                
                                client = Client(account_sid, auth_token)
                                msg = client.messages.create(
                                    body="URGENT (Gateway Alert): AI System Confirms Mastitis. Please begin isolation and treatment.",
                                    messaging_service_sid=messaging_service_sid,
                                    to=FARMER_NUM
                                )
                                st.success(f"✅ REAL SMS Delivered directly to {FARMER_NUM}. Twilio ID: {msg.sid}")
                            except Exception as e:
                                st.error(f"❌ Twilio API Error: {str(e)}\n\n(Did you replace '[AuthToken]' with your real token inside app.py?)")
                else:
                    st.warning(f"**Final Fusion Status:** DIFFERENTIAL DIAGNOSIS (Fever / Systemic).")
                    st.write("Despite abnormal chemistry, the Vision verification did not detect localized mastitis.")
                    log_inference(vision_prob, "SYSTEMIC FEVER (No Mastitis)", "Tier-2 Vision Gateway")


# ==========================================
# MODULE 2: MILKING BARN (Multimodal Fusion)
# ==========================================
elif module_selection == "🏡 Milking Barn":
    st.title("🏡 Milking Barn Multimodal Engine")
    st.markdown("Simultaneous prediction framework for localized edge devices processing Thermal/Sensor arrays alongside Camera data.")
    
    input_features = get_tabular_inputs()
    
    st.markdown("---")
    st.subheader("📷 Step 2: Barn Camera Upload")
    uploaded_image = st.file_uploader("Upload Udder Image to Multimodal Engine", type=["jpg", "png", "jpeg"])
    
    if st.button("🚀 RUN MULTIMODAL FUSION", type="primary"):
        if csv_model is None or vision_model is None:
            st.error("⚠️ Ensure both `csv_model.h5` and `vision_model.h5` are trained. Wait for image data to be supplied to train the vision model.")
        elif uploaded_image is None:
            st.warning("⚠️ The Multimodal Engine requires an Image. Please upload an image.")
        else:
            with st.spinner("Processing Edge Data through Fused Neural Networks..."):
                # Tabular processing
                scaled_input = scaler.transform(input_features)
                tabular_prob = csv_model.predict(scaled_input)[0][0]
                
                # Vision processing
                image = Image.open(uploaded_image).convert('RGB')
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized) / 255.0  
                img_batch = np.expand_dims(img_array, axis=0) 
                vision_prob = vision_model.predict(img_batch)[0][0]
                
                # Generate Heatmap
                heatmap = make_gradcam_heatmap(img_batch, vision_model)
                heatmap = np.uint8(255 * heatmap)
                img_cv = np.array(image)
                heatmap_resized = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
                heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
                superimposed_img = cv2.addWeighted(img_cv, 0.6, heatmap_colored, 0.4, 0)
                
                # Fusion Math (40% Chem, 60% Vision)
                fusion_score = (tabular_prob * 0.4) + (vision_prob * 0.6)
                
                st.success("✅ Fusion Diagnosis Complete")
                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Gateway 1 (Chemical) Prob", f"{tabular_prob*100:.1f}%")
                res_col2.metric("Gateway 2 (Spatial) Prob", f"{vision_prob*100:.1f}%")
                res_col3.metric("Latent Fusion Score", f"{fusion_score*100:.1f}%")
                
                st.markdown("---")
                v_col1, v_col2 = st.columns(2)
                v_col1.image(image, caption="Base Image Input", use_column_width=True)
                v_col2.image(superimposed_img, caption="Grad-CAM Spatial Focus", use_column_width=True)

                if fusion_score > 0.65:
                    st.error("### **Final Diagnosis: SEVERE LOCALIZED MASTITIS**")
                    st.write("Aggregated signals confirm disease. Immediate action required.")
                    log_inference(fusion_score, "SEVERE LOCALIZED MASTITIS", "Milking Barn (MultiModal)")
                elif tabular_prob > 0.5 and vision_prob < 0.4:
                    st.warning("### **Final Diagnosis: HIGH CHEMICAL LOAD, NO SPATIAL INFECTION**")
                    st.write("The system detects a differential issue (possible heat stress or non-localized fever).")
                    log_inference(fusion_score, "HIGH CHEMICAL LOAD (Systemic)", "Milking Barn (MultiModal)")
                else:
                    st.success("### **Final Diagnosis: HEALTHY**")
                    log_inference(fusion_score, "HEALTHY", "Milking Barn (MultiModal)")


# ==========================================
# HISTORICAL AUDIT LOG (Both Modules)
# ==========================================
st.sidebar.markdown("---")
st.sidebar.title("🗄️ System Auditing")
if st.sidebar.checkbox("View Historical Inference Log"):
    st.subheader("Historical Session Database")
    st.markdown("This Cyber-Physical log captures all transactions natively in the edge ecosystem.")
    if os.path.exists(LOG_FILE):
        history_df = pd.read_csv(LOG_FILE)
        # Show most recent at the top
        st.dataframe(history_df.iloc[::-1].reset_index(drop=True), width=1500)
    else:
        st.info("No historical inferences recorded yet. Run a prediction to initialize the database.")
