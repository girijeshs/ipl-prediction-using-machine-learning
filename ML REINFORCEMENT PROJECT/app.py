from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle
import os

app = Flask(__name__, template_folder="frontend")

# Load models
with open('model/best_xgb.pkl', 'rb') as f:
    best_xgb = pickle.load(f)
with open('model/encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)
with open('model/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        user_data = pd.DataFrame([data])

        # Check categories
        for col in user_data.columns:
            if col in encoder.feature_names_in_:
                unique_values = encoder.categories_[list(encoder.feature_names_in_).index(col)]
                if user_data[col][0] not in unique_values:
                    return jsonify({
                        'error': f"'{user_data[col][0]}' not found in training data for {col}.",
                        'options': list(unique_values)
                    }), 400

        user_encoded = encoder.transform(user_data)
        user_pred = best_xgb.predict(user_encoded)
        user_pred_team = label_encoder.inverse_transform(user_pred)[0]
        probabilities = best_xgb.predict_proba(user_encoded)[0]
        max_prob = max(probabilities)
        return jsonify({
            'predicted_winner': user_pred_team,
            'confidence': round(float(max_prob), 4)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)