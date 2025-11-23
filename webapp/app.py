import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS 
import pickle
import re 
import os 

MODEL_PATH = 'deployables/binary-sentiment-BiLSTM.keras'  
TOKENIZER_PATH = 'deployables/Tokenizer.pickle'         
MAX_SEQUENCE_LENGTH = 30

def custom_preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '<url>', text)
    text = re.sub(r'@\S+', '<user>', text)
    text = re.sub(r'[^a-z0-9<>]', ' ', text)
    text = ' '.join(text.split())
    return text

app = Flask(__name__)
CORS(app) 

model = None
tokenizer = None

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Keras Model loaded: {MODEL_PATH}")

    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    print(f"Tokenizer loaded: {TOKENIZER_PATH}")

except Exception as e:
    print(f"Initialization of Keras Model/ Tokenizer FAILED.")
    print(f"Error: {e}")



@app.route('/', methods=['GET'])
def serve_index():
    return render_template('index.html')

@app.route('/predict_sentiment', methods=['POST'])
def predict_sentiment():
    
    if model is None or tokenizer is None:
        return jsonify({"error": "Server initialization incomplete. Model/ Tokenizer missing."}), 503
        
    try:
        data = request.get_json(force=True)
        tweet_text = data.get('text', '')

        if not tweet_text:
            return jsonify({"error": "No text provided in 'text' field."}), 400


        cleaned_text = custom_preprocess(tweet_text) 
        
        sequence = tokenizer.texts_to_sequences([cleaned_text])

        padded_sequence = tf.keras.preprocessing.sequence.pad_sequences(
            sequence, 
            maxlen=MAX_SEQUENCE_LENGTH,
            padding='post',
            truncating='post'
        )

        prediction_score = model.predict(padded_sequence, verbose=0)[0][0] 

        sentiment = 'Positive' if prediction_score >= 0.5 else 'Negative'
        
        return jsonify({
            'sentiment': sentiment,
            'confidence': float(prediction_score), 
            'input_text': tweet_text
        })

    except Exception as e:
        app.logger.error(f"Prediction logic failed for text: {tweet_text}. Error: {e}")
        return jsonify({"error": "Internal server error during prediction."}), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=3000, debug=True)