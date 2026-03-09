from flask import Flask, request, jsonify, render_template
import pickle as pk
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler as ss

Application=Flask(__name__)
app=Application

########### import pickle files ##############
ridge=pk.load(open('models/ridge.pkl', 'rb'))
ss=pk.load(open('models/scaler.pkl', 'rb'))

@app.route('/')
def hello_world():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method=='POST':

        Temperature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        Ws=float(request.form.get('Ws'))
        Rain=float(request.form.get('Rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        Classes=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))

        new_scaled_data=ss.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        result=ridge.predict(new_scaled_data)

        return render_template('home.html', results=result[0])
    else:
        return render_template('home.html')

if __name__=='__main__':
    app.run(debug=True)