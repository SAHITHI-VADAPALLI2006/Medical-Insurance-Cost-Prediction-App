# Medical Insurance Cost Prediction App

A **Machine Learning project** to predict medical insurance charges using a regression model **trained by me**, with a Streamlit web app for interactive predictions and a Google Colab notebook for experimentation.

---

##  Project Description

This project predicts the expected insurance charges for a customer using machine learning.  

- **Streamlit app (`app.py`)**: Enter customer details and get instant insurance charge predictions.  
- **Trained model (`insurance_model.pkl`)** and **scaler (`insurance_scaler.pkl`)**: Regression model **trained by me using the Medical Cost Personal Dataset from Kaggle**.  
- **Google Colab notebook (`insurance_cost_regression.ipynb`)**: Contains step-by-step workflow including data exploration, preprocessing, and model training.

---

##  Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit application for interactive insurance charge prediction |
| `insurance_cost_regression.ipynb` | Google Colab notebook with analysis, EDA, and model training |
| `insurance_model.pkl` | Regression model trained by me |
| `insurance_scaler.pkl` | Feature scaler used by the model |
| `.gitattributes` | Git LFS configuration for large `.pkl` files |

---

##  How to Run Streamlit App

1. Make sure Python 3.8+ is installed.  
2. Install required packages:

    ```bash
    pip install streamlit pandas scikit-learn numpy
    ```

3. Run the app:

    ```bash
    streamlit run app.py
    ```

- The app will open in your default browser.  
- Enter customer details to get predicted insurance charges instantly.

---


##  Requirements

- Python 3.8+  
- streamlit  
- pandas  
- numpy  
- scikit-learn  

---

##  Dataset

- Dataset used to train the regression model: **[Medical Cost Personal Dataset – Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)**  
- Download it if you want to reproduce the model training.
