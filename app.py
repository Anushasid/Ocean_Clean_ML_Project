
from flask import Flask, request, render_template, jsonify
from model import predict_waste # Updated import
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB max upload size

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receive image, predict multiple waste types, and return JSON response."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # The predict_waste function now returns a status and a list of items
            status, items = predict_waste(filepath)
            
            return jsonify({
                'status': status,
                'predictions': items,
                'image_path': filepath
            })
        except Exception as e:
            # Catch errors from model loading or prediction
            return jsonify({'error': f'Error during prediction: {str(e)}'}), 500
    
    return jsonify({'error': 'An unknown error occurred'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5050)