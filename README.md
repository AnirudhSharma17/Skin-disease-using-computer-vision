# Skin-disease-using-computer-vision

# 🔬 Multi-Tenant Federated Learning Pipeline for Skin Disease Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, privacy-preserving machine learning workspace designed to classify 10 distinct categories of skin pathologies from clinical and dermoscopic imagery. This repository implements a unified script setup capable of aggregating features across distributed, isolated data silos (`client_1`, `client_2`, `client_3`) without centralizing raw, highly sensitive patient medical data.

---

## 📌 Features & Architectural Highlights

In clinical AI deployment, data privacy regulations (e.g., HIPAA, GDPR) prevent pooling medical scans into a centralized server. This project resolves that bottleneck through a simulated federated framework and joint validation architecture.

* **All-in-One Multi-Routine System:** A single, consolidated script (`main_app.py`) houses the neural network definition, preprocessing logic, model optimization loop, model evaluator, and the Streamlit web dashboard.
* **Advanced Backbone Integration:** Leverages **EfficientNet-B4** via compound scaling to extract deep structural variation patterns from highly similar scaly skin anomalies, with an available fallback to **ResNet-18**.
* **Truncation Resilience Engine:** Employs low-level streaming byte configuration adjustments within the Pillow backend to prevent long training loops from throwing runtime I/O exceptions on corrupt image files.
* **Interactive Operations GUI:** A clean Streamlit application that handles live file-drop user diagnostics and automatically maps out cross-client dataset imbalance variations.

---

## 📊 Dataset Architecture & Non-IID Layout

The directory structure mimics a real-world medical data environment. Images are distributed unevenly across separate client directories, creating a challenging **Non-IID (Non-Independent and Identically Distributed)** data space. An independent `global_test` folder provides an unseen benchmark to test the aggregated model's accuracy.

```text
Skin Disease Dataset f/
├── client_1/                   # Isolated Local Site 1 Data
├── client_2/                   # Isolated Local Site 2 Data
├── client_3/                   # Isolated Local Site 3 Data
│   ├── Acne/
│   ├── Cellulitis/
│   ├── Chicken pox/
│   ├── Eczema (Atopic Dermatitis)/
│   ├── Fungal Infections (Tinea Ringworm)/
│   ├── Impetigo/
│   ├── Psoriasis/
│   ├── Scabies/
│   ├── Urticaria (Hives)/
│   └── Vitiligo or pigment disorder/
└── global_test/                # Central Benchmark Validation Hub (10 sub-folders)
