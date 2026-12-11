"""Educational Streamlit loan-status classification demonstration."""
import base64
import pandas as pd
import streamlit as st
from utils import ROOT, FEATURES, encode

st.set_page_config(page_title='Loan Prediction')

@st.cache_data
def load_data():
    return pd.read_csv(ROOT/'test.csv')

@st.cache_resource
def load_model():
    # Train in the deployed environment; avoid cross-version pickle loading.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    raw = pd.read_csv(ROOT / 'train.csv', dtype={'Dependents': str})
    y = raw.pop('Loan_Status').map({'N': 0, 'Y': 1})
    a, _, ya, _ = train_test_split(raw, y, test_size=.15, random_state=3)
    a = a.copy()
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']:
        a[col] = a[col].fillna(a[col].mode()[0])
    for col in ['LoanAmount', 'Loan_Amount_Term']:
        a[col] = a[col].fillna(a[col].median())
    model = RandomForestClassifier(
        n_estimators=1000, max_features=15, max_depth=5,
        bootstrap=True, random_state=3,
    )
    model.fit(encode(a), ya)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError('Model feature schema does not match application.')
    return model


def animation(filename):
    # Only fixed, bundled image assets are rendered; no user-controlled HTML.
    data = base64.b64encode((ROOT/filename).read_bytes()).decode('ascii')
    st.markdown(f'<img src="data:image/gif;base64,{data}" alt="Prediction result" style="max-width:100%;width:440px">',unsafe_allow_html=True)

page = st.sidebar.selectbox('Select Page',['Home','Prediction'])
st.sidebar.caption('Educational demonstration only; not a real lending decision. Use fictional inputs.')
if page == 'Home':
    st.title('LOAN PREDICTION :')
    st.image(str(ROOT/'loan_image.jpg'))
    st.write('@DSU for learning purposes only')
    st.markdown('Dataset :')
    data = load_data()
    # The loan ID is not a model feature; omit it from the hosted preview.
    st.dataframe(data.drop(columns=['Loan_ID'],errors='ignore').head())
    st.markdown('Applicant Income VS Loan Amount')
    st.bar_chart(data[['ApplicantIncome','LoanAmount']].head(20))
    with st.expander('What this app is doing'):
        st.write('A Random Forest classifier estimates the historical loan approval label using 16 encoded features. This classroom model is not validated for actual lending decisions or fairness. LoanAmount is expressed in thousands; chart values retain their original dataset units.')
else:
    st.subheader('Enter applicant information to estimate the loan status.')
    st.sidebar.header('Information about the client :')
    s=st.sidebar
    row={
        'Gender':s.radio('Gender',['Male','Female']),
        'Married':s.radio('Married',['No','Yes']),
        'Self_Employed':s.radio('Self Employed',['No','Yes']),
        'Dependents':s.radio('Dependents',['0','1','2','3+']),
        'Education':s.radio('Education',['Graduate','Not Graduate']),
        'ApplicantIncome':s.slider('ApplicantIncome',0,10000,0),
        'CoapplicantIncome':s.slider('CoapplicantIncome',0,10000,0),
        'LoanAmount':s.slider('LoanAmount in K$',9.0,700.0,200.0),
        'Loan_Amount_Term':s.selectbox('Loan_Amount_Term',[12.0,36.0,60.0,84.0,120.0,180.0,240.0,300.0,360.0]),
        'Credit_History':s.radio('Credit_History',[0.0,1.0]),
        'Property_Area':s.radio('Property_Area',['Rural','Urban','Semiurban']),
    }
    features = encode(pd.DataFrame([row]))
    with st.expander('Encoded model input'):
        st.dataframe(features)
    if st.button('Predict'):
        prediction = int(load_model().predict(features)[0])
        if prediction == 1:
            st.success('Model prediction: loan approved.')
            animation('6m-rain.gif')
        else:
            st.error('Model prediction: loan not approved.')
            animation('green-cola-no.gif')
