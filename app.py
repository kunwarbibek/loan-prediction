from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler once at startup
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Parse input from form
        data = {
            'no_of_dependents': int(request.form['no_of_dependents']),
            'education': int(request.form['education']),
            'self_employed': int(request.form['self_employed']),
            'income_annum': float(request.form['income_annum']),
            'loan_amount': float(request.form['loan_amount']),
            'loan_term': float(request.form['loan_term']),
            'cibil_score': float(request.form['cibil_score']),
            'assets': float(request.form['assets']),
        }

        # Prepare features for prediction
        features = np.array([[ 
            data['no_of_dependents'],
            data['education'],
            data['self_employed'],
            data['income_annum'],
            data['loan_amount'],
            data['loan_term'],
            data['cibil_score'],
            data['assets'],
        ]])

        # Scale features
        features_scaled = scaler.transform(features)

        # Predict
        prediction_numeric = model.predict(features_scaled)[0]

        # Map prediction to label
        prediction_map = {0: 'Loan Denied', 1: 'Loan Approved'}
        prediction_text = prediction_map.get(prediction_numeric, 'Unknown')

        return render_template('index.html', prediction=prediction_text)
    
    except Exception as e:
        # In case of error, show error message on the page
        return render_template('index.html', prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
