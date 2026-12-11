"""Rebuild the tutorial Random Forest from the supplied training CSV."""
import pickle
import json
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils import ROOT, encode, FEATURES


def train():
    raw = pd.read_csv(ROOT / 'train.csv', dtype={'Dependents': str})
    y = raw.pop('Loan_Status').map({'N':0,'Y':1})
    a,b,ya,yb = train_test_split(raw,y,test_size=.15,random_state=3)
    a,b = a.copy(),b.copy()
    for col in ['Gender','Married','Dependents','Self_Employed','Credit_History']:
        fill = a[col].mode()[0]
        a[col] = a[col].fillna(fill); b[col] = b[col].fillna(fill)
    for col in ['LoanAmount','Loan_Amount_Term']:
        fill = a[col].median()
        a[col] = a[col].fillna(fill); b[col] = b[col].fillna(fill)
    X,Z = encode(a),encode(b)
    model = RandomForestClassifier(n_estimators=1000,max_features=15,max_depth=5,bootstrap=True,random_state=3)
    model.fit(X,ya)
    score = accuracy_score(yb,model.predict(Z))
    with (ROOT/'RF.sav').open('wb') as f: pickle.dump(model,f)
    report = {'scikit_learn':sklearn.__version__,'training_rows':len(a),'evaluation_rows':len(b),'accuracy':float(score),'features':FEATURES,'random_state':3}
    (ROOT/'model_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': train()
