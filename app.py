from flask import Flask, render_template, request
import pickle
import json
import numpy as np

app = Flask(__name__)

# Load model and columns
model = pickle.load(open('bangalore_home_prices_model.pickle', 'rb'))
with open('columns.json', 'r') as f:
    data_columns = json.load(f)['data_columns']

@app.route('/')
def home():
    locations = [col for col in data_columns[3:]]
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    sqft = float(request.form['sqft'])
    bath = int(request.form['bath'])
    bhk = int(request.form['bhk'])
    location = request.form['location']

    x = np.zeros(len(data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if location in data_columns:
        loc_index = data_columns.index(location)
        x[loc_index] = 1

    prediction = model.predict([x])[0]
    return render_template('index.html', locations=data_columns[3:], prediction_text=f"Estimated Price: ₹ {prediction:.2f} Lakhs")

if __name__ == "__main__":
    app.run(debug=True)
