src/preprocessing.py

import pandas as pd

def preprocess(data):

    data=data.dropna()

    data['Date']=pd.to_datetime(data['Date'])

    return data

    from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

def train(data):

    X=data[['PatientAdmissions',
            'Discharges',
            'BedOccupancy',
            'StaffCount']]

    y=data['PlacementDemand']

    X_train,X_test,y_train,y_test=\
    train_test_split(
    X,y,
    test_size=0.2,
    random_state=42)

    model=RandomForestRegressor()

    model.fit(X_train,y_train)

    joblib.dump(
        model,
        'outputs/model.pkl'
    )

    return model
