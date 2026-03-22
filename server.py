from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import joblib, json, pandas as pd

app  = Flask(__name__)
CORS(app)

model     = joblib.load('model.pkl')
feat_cols = joblib.load('feature_cols.pkl')
meta      = json.load(open('model_metadata.json'))

@app.route('/')
def index():
    return send_file('er_demo_FINAL.html')

@app.route('/metadata')
def metadata():
    return jsonify(meta)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    row  = {col: 0 for col in feat_cols}
    row['Nurse-to-Patient Ratio']  = float(data.get('npratio',     3))
    row['Specialist Availability'] = float(data.get('specialists', 5))
    row['Facility Size (Beds)']    = float(data.get('beds',       100))
    row['Hour']                    = float(data.get('hour',        14))
    def ohe(prefix, val):
        col = f'{prefix}_{val}'
        if col in row: row[col] = 1
    ohe('Hospital ID',   data.get('hospital',  'HOSP-1'))
    ohe('Region',        data.get('region',    'Urban'))
    ohe('Day of Week',   data.get('dayofweek', 'Friday'))
    ohe('Season',        data.get('season',    'Fall'))
    ohe('Time of Day',   data.get('timeofday', 'Afternoon'))
    ohe('Urgency Level', data.get('urgency',   'Medium'))
    df_row = pd.DataFrame([row])[feat_cols]
    pred   = float(model.predict(df_row)[0])
    pred   = round(max(1.0, pred), 1)
    mae    = meta['mae']
    return jsonify({
        'wait_time': pred,
        'lower':     round(max(1.0, pred - mae), 1),
        'upper':     round(pred + mae, 1),
        'model':     meta['model_name'],
        'r2':        meta['r2'],
        'mae':       mae
    })

if __name__ == '__main__':
    print("\n  Demo running at: http://localhost:5000\n")
    app.run(port=5000, debug=False)
