from flask import Flask,render_template,request
import joblib
import librosa
import numpy as np
import pandas as pd
from keras.models import load_model
from voice_model import record_audio

app=Flask(__name__)
model=load_model("emotion_model.keras")
encoder=joblib.load("label_encoder.pkl")

def extract_mfcc(filename):
    y, sr= librosa.load(
        filename,
        duration=3,
        offset=0.5
    )
    mfcc=np.mean(
        librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=40
        ).T,
        axis=0
    )
    return mfcc

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    # get user input
    audio_file=record_audio()
    mfcc=extract_mfcc(audio_file)

    mfcc=np.expand_dims(mfcc, axis=1)
    mfcc=np.expand_dims(mfcc, axis=0)

    prediction=model.predict(mfcc)
    predicted_index=np.argmax(prediction)
    emotion=encoder.categories_[0][predicted_index].capitalize()
    confidence=prediction[0][predicted_index]*100

    return render_template(
        "index.html",
        prediction_text=f"Detected emoption: {emotion}",
        confidence=f"{confidence:.2f}%"            
    )
    
if __name__ == "__main__":
    app.run(debug=True)
