
import os
import time
import pandas as pd
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

# Import custom modules
from models import load_fine_tuned_model

st.set_page_config(page_title="Derma-AI Portal", layout="wide", page_icon="Anirudh")
st.title("Skin Disease Diagnostic Portal")
st.markdown("---")

DATASET_DIR = "./Skin Disease Dataset for Federated Learning"
MODEL_WEIGHTS_PATH = "./fine_tuned_skin_model.pth"

if not os.path.exists(DATASET_DIR):
    st.error(f"Path Error: Unable to locate directory folder '{DATASET_DIR}'.")
    st.stop()

# Class configuration extraction checks
clients = sorted([f for f in os.listdir(DATASET_DIR) if f.startswith("client_")])
sample_client = clients[0] if clients else st.stop()
class_ref_dir = os.path.join(DATASET_DIR, sample_client)
global_classes = sorted([d for d in os.listdir(class_ref_dir) if os.path.isdir(os.path.join(class_ref_dir, d))])

# --- SIDEBAR ENGINE PANEL ---
st.sidebar.header("Model Architecture Settings")
backbone_select = st.sidebar.selectbox("Model Backbone Profile", ["resnet", "efficientnet"])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@st.cache_resource
def get_cached_model(path, num_classes, backbone, _device):
    if not os.path.exists(path):
        return None
    return load_fine_tuned_model(path, num_classes, backbone, _device)

loaded_model = get_cached_model(MODEL_WEIGHTS_PATH, len(global_classes), backbone_select, device)

if loaded_model is None:
    st.sidebar.error("Saved model weights file missing! Run `train_and_save.py` first.")
else:
    st.sidebar.success("Fine-Tuned Weights Online")

tab1, tab2 = st.tabs(["Dataset Profiler", " Live Diagnosis Portal"])

# ==========================================
# TAB 1: DATASET PROFILER
# ==========================================
with tab1:
    st.header("Active Data Distribution Analytics")
    
    distribution_records = []
    for client in clients:
        for cls in global_classes:
            target_path = os.path.join(DATASET_DIR, client, cls)
            count = len(os.listdir(target_path)) if os.path.exists(target_path) else 0
            distribution_records.append({"Client Site": client, "Pathology Type": cls, "Scan Count": count})
            
    df_dist = pd.DataFrame(distribution_records)
    pivot_table = df_dist.pivot(index="Pathology Type", columns="Client Site", values="Scan Count").fillna(0).astype(int)
    
    col_m, col_c = st.columns([1, 2])
    with col_m:
        st.write("### Data Volume Matrix")
        st.dataframe(pivot_table, use_container_width=True)
    with col_c:
        st.write("### Distribution Chart")
        st.bar_chart(pivot_table)

# ==========================================
# TAB 2: LIVE DIAGNOSIS PORTAL
# ==========================================
with tab2:
    st.header("Instant Neural Diagnosis Engine")
    
    if loaded_model is None:
        st.error(f"Inference locked. Please generate your fine-tuned model file as `{MODEL_WEIGHTS_PATH}` via your local CLI environment.")
    else:
        col_inf1, col_inf2 = st.columns([1, 1])
        with col_inf1:
            st.write("### Target Upload")
            uploaded_file = st.file_uploader("Drop patient scan image here:", type=["jpg", "png", "jpeg"])
            if uploaded_file:
                input_image = Image.open(uploaded_file).convert('RGB')
                st.image(input_image, caption="Uploaded Patient Record", width=300)
                
        with col_inf2:
            st.write("### Diagnostic Results")
            if uploaded_file:
                with st.spinner("Processing image pixels across neural array layer..."):
                    eval_transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    tensor_img = eval_transform(input_image).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        logits = loaded_model(tensor_img)
                        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
                        
                    results = [{"Disease Category": c, "Confidence Rating": float(p)} for c, p in zip(global_classes, probabilities)]
                    df_res = pd.DataFrame(results).sort_values(by="Confidence Rating", ascending=False)
                    
                    st.dataframe(df_res.reset_index(drop=True).style.format({"Confidence Rating": "{:.2%}"}), use_container_width=True)
                    
                    top_hit = df_res.iloc[0]["Disease Category"]
                    top_conf = df_res.iloc[0]["Confidence Rating"] * 100
                    st.success(f"**Primary Diagnosis Flag:** {top_hit} ({top_conf:.2f}% Confidence Match)")
            else:
                st.info("Drop a valid medical scan into the loader file upload area to run inference.")