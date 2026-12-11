"""Shared, named feature encoding for training and inference."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
NUM = ['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']
FEATURES = NUM + ['Male','Married_yes','Dependents_0','Dependents_1','Dependents_2','Dependents_3+','Graduate','Self_Employed_yes','Rural','Semiurban','Urban']


def encode(raw):
    out = raw[NUM].astype(float).copy()
    for col, source, value in [('Male','Gender','Male'),('Married_yes','Married','Yes'),('Graduate','Education','Graduate'),('Self_Employed_yes','Self_Employed','Yes')]:
        out[col] = (raw[source] == value).astype(int)
    for d in ['0','1','2','3+']:
        out[f'Dependents_{d}'] = (raw['Dependents'].astype(str) == d).astype(int)
    for area in ['Rural','Semiurban','Urban']:
        out[area] = (raw['Property_Area'] == area).astype(int)
    return out[FEATURES]


def sample(income=4314, credit=1.0, **overrides):
    row = dict(ApplicantIncome=income, CoapplicantIncome=0, LoanAmount=200.0,
               Loan_Amount_Term=180.0, Credit_History=credit, Gender='Male',
               Married='No', Self_Employed='No', Dependents='0', Education='Graduate', Property_Area='Urban')
    row.update(overrides)
    return encode(pd.DataFrame([row]))
