from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model & scaler
knn = pickle.load(open('model_knn.pkl', 'rb'))
sc = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    hypertension = int(request.form['hypertension'])
    heart_disease = int(request.form['heart_disease'])
    berat_badan = float(request.form['berat_badan'])
    tinggi_badan = float(request.form['tinggi_badan'])
    HbA1c_level = float(request.form['HbA1c_level'])
    blood_glucose_level = float(request.form['blood_glucose_level'])

    bmi = berat_badan / ((tinggi_badan/100)**2)

    data_baru = [[hypertension, heart_disease, bmi, HbA1c_level, blood_glucose_level]]
    data_scaled = sc.transform(data_baru)

    prediksi = knn.predict(data_scaled)[0]

    if prediksi == 1:
        hasil = "Berisiko Diabetes"
    else:
        hasil = "Tidak Diabetes"

    return render_template('index.html', prediction=hasil, bmi=round(bmi,2))

if __name__ == "__main__":
    app.run(debug=True)
