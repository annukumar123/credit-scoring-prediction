import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

df=pd.read_csv(r'C:\Users\ANNU\OneDrive\Desktop\MLCreditscoring\credit_risk_dataset.csv')

df=df.rename(columns={
    'person_age':'Age',
    'person_income':'annual_income',
    'person_home_ownership':'home_ownership',
    'person_emp_length':'employment_length',
    'loan_intent':'loan_purpose',
    'loan_grade':'Credit_grade',
    'loan_amnt':'loan_amount',
    'loan_int_rate':'interest_rate',
    'loan_status':'Target',
    'loan_percent_income':'Debt_income_ratio',
    'cb_person_default_on_file':'credit_history',
    'cb_person_cred_hist_length':'credit_history_length'
    })

df=df[(df['Age']<=100) & (df['employment_length']<=60)]

X=df.drop(columns=['Target'])
Y=df['Target']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

numerical_features=['Age','annual_income','employment_length','loan_amount','interest_rate','Debt_income_ratio','credit_history_length']
categorical_features=['home_ownership','loan_purpose','Credit_grade','credit_history']

numerical_transformer=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])

categorical_transformer=OneHotEncoder(handle_unknown='ignore')

preprocessor=ColumnTransformer(
    transformers=[
    ('num',numerical_transformer,numerical_features),
    ('cat',categorical_transformer,categorical_features)
])
model=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('classifier',RandomForestClassifier(n_estimators=100,random_state=42))
])

model.fit(X_train,Y_train)

Y_pred=model.predict(X_test)
accuracy=accuracy_score(Y_test,Y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

with open('credit_risk_model.pkl','wb') as f:
    pickle.dump(model,f)

print("Model trained and saved successfully.")