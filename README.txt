SHOPPULSE AI - E-COMMERCE CUSTOMER PURCHASE PREDICTION

PROJECT CONTENTS
- app.py: Streamlit dashboard (six pages)
- artifacts/: dataset, model, model comparison, threshold analysis,
  test metrics and held-out session predictions from the Colab workflow
- requirements.txt: Python dependencies

WINDOWS SETUP (Python 3.12 recommended)
1. Extract this ZIP.
2. Open the ShopPulse_AI folder.
3. Click the File Explorer address bar, type cmd, and press Enter.
4. Run these commands one at a time:

   py -3.12 -m venv venv
   venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m streamlit run app.py

5. Open the Local URL shown in Command Prompt (usually http://localhost:8501).

MODEL COMPATIBILITY NOTE
The original Colab model pickle may not load across scikit-learn versions.
The dashboard now detects that situation and rebuilds the Logistic Regression
pipeline from artifacts/ecommerce_sessions.csv using the scikit-learn version
installed in the active environment. The rebuilt model is saved locally in
artifacts/purchase_prediction_model.pkl. The included comparison and held-out
test reports remain the results produced by the original Colab workflow.

IMPORTANT
The supplied dataset is synthetic starter data. Predictions are estimates,
not guarantees. Do not automatically target or exclude customers solely from
model predictions; use human review and validate on real data before use.


DARK THEME UPDATE
The dashboard now uses a dark navy analytics interface with colorful Plotly charts. All six pages and the existing model workflow are retained.
