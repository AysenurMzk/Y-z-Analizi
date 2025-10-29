from flask import Flask, render_template, request, jsonify
import base64
from PIL import Image
import numpy as np
import io
from yuz import decode_base64_and_predict  # yuz.py'den import edilen fonksiyon

app = Flask(__name__)

# Ana sayfa
@app.route('/')
def home():
    return render_template('giris.html')  # 'giris.html' template olarak çağrılır

# Giriş2 sayfası
@app.route('/giris2')
def giris2():
    return render_template('giris2.html')  # 'giris2.html' template olarak çağrılır

# Duygu tahminini yapmak için endpoint
@app.route('/predict_emotion', methods=['POST'])
def predict_emotion():
    data = request.get_json()
    img_data = data['image']

    try:
        predicted_emotion = decode_base64_and_predict(img_data)
        return jsonify({'emotion': predicted_emotion})  # Tahmini geri gönder
    except Exception as e:
        print(f"Error in prediction: {str(e)}")  # Hata mesajını yazdır
        return jsonify({'error': 'Error processing the image'}), 500  # 500 hatası ile error mesajı gönder


if __name__ == '__main__':
    app.run(debug=True)
