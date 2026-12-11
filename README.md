# INFS784 — Streamlit loan prediction demonstration

Reconstructed from the instructor's current-semester files and previous screenshots, not a recovered copy of the April application. Educational use only: this predicts historical loan approval labels, not the probability of repayment. The model includes sensitive attributes and has not been assessed for lending fairness; do not use for actual credit decisions or enter personal information.

## Run locally (optional)
Use Python 3.13 and a virtual environment, then:

```shell
python -m pip install -r requirements.txt
python -m streamlit run run1.py --server.address 127.0.0.1
```

## Deploy
Confirm permission to upload the course materials and datasets to cloud services. Upload the extracted files into a private GitHub repository, then open https://share.streamlit.io/ and create an app from that repo, branch main, entry point `run1.py`. Select Python 3.13 in advanced settings. Keep access private and invite the instructor if appropriate. No secrets or tunnels are required. Check deployment logs and test both outcomes before submission.

## Test examples
Use Male, No (Married), No (Self Employed), 0 dependents, Graduate, Urban, 180-month term, credit history 1.0, coapplicant income 0 and loan amount 200.0 (thousands). Applicant income 4314 predicts approval; income 0 predicts rejection. These predictions were verified against the reconstructed model directly; the browser UI has not been exercised.

## Changes
- Replaced outdated Streamlit cache decorators and broken CSV reference; restored the Home page with dataset/chart. Loan IDs are omitted from the displayed preview (the original CSVs are retained).
- Consistent named features and 0/1 categorical encoding in training and prediction. Property order Rural, Semiurban, Urban matches the tutorial notebook's one-hot order.
- Rebuilt RF.sav from the provided train.csv with scikit-learn 1.8.0 instead of deserializing the instructor's old model. Original forest hyperparameters retained, deterministic random seed added, missing value imputation fitted only on the training split.
- Held-out accuracy: 81/93 = 87.10% (521 training rows). See model_metrics.json. This is a single evaluation split, not a production validation.
- Resolved assets relative to the app directory and removed unnecessary dependencies. Pinned core Python packages.

To rebuild and test the model:

```shell
python train_model.py
python -m unittest -v test_model
```

`test_results.txt` records actual offline unit tests. Python source compilation and direct model tests passed under Python 3.13.5. Streamlit was unavailable in the reconstruction environment, so its dependency installation, UI, and cloud deployment are still unverified. Never replace RF.sav with an untrusted pickle.
