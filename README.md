# ShopPulse AI – E-Commerce Customer Purchase Prediction

## Contents
- `03_ecommerce_purchase.csv`: supplied synthetic starter dataset
- `data_dictionary.csv`: field definitions and target
- `ShopPulse_AI_Technical_Report.docx`: technical report
- `ShopPulse_AI_Presentation.pptx`: presentation starter
- `ShopPulse_AI_Colab_Code.ipynb`: Colab modelling workflow
- `app.py`: Streamlit dashboard
- `artifacts/`: model, model comparison, threshold analysis, test metrics and session predictions
- EDA CSV/JSON evidence files

## Run locally (Windows)
```bat
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## Run in Google Colab
Open `ShopPulse_AI_Colab_Code.ipynb`, run cells in order, and upload the supplied CSV when prompted. The notebook exports model artifacts. Upload the separately supplied `app.py` if the notebook asks for it.

## Important
The supplied dataset is synthetic starter data. Results are educational prototype metrics, not validated real-world performance. Do not make decisions about individual customers solely from model predictions.

## Before final submission
1. The notebook now includes a DummyClassifier majority-class baseline alongside the five required classifiers.
2. Run the app on the actual submission machine and capture screenshots.
3. Record fresh manually entered input tests in a test log (do not reuse training/test rows); this still requires a real run on your machine.
4. Upload the complete folder to GitHub and add the repository URL here.
5. Complete and rehearse the presentation/live demonstration.

The serialized model was created with scikit-learn 1.6.1; keep this pinned version when loading the supplied model artifact. The single-session predictor includes an analyst-adjustable threshold. The notebook reports validation false-positive/false-negative trade-offs; the threshold is selected using validation F1 and the held-out test set is not used for tuning.
