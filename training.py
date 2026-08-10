import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from IPython.display import Audio
import warnings
warnings.filterwarnings('ignore')
import os
import sounddevice as sd
import soundfile as sf
import joblib




# dataset loading
path = r'TESS Toronto emotional speech set data'
print(os.path.exists(path))
paths=[]
labels=[]
for dirname, _, filenames in os.walk(path):
    for filename in filenames:
        paths.append(os.path.join(dirname, filename))
        print(filename)
        label=filename.split('_')[-1]
        
        label=label.split('.')[0]
        label=labels.append(label.lower())

print("Total files:", len(paths))
print("Total labels:", len(labels))        
print("dataset is loaded")

print(paths[:5])
print(labels[:5])

# create a dataframe
df=pd.DataFrame()
df['speech']= paths
df['labels']= labels
print(df.head())

print(df['labels'].value_counts())

# exploratory data analysis
# plt.figure(figsize=(8,6))
# sns.countplot(df['labels'])
# plt.show()

# def waveplot(data,sr,emotion):
#     plt.figure(figsize=(10,4))
#     plt.title(emotion,size=20)
#     librosa.display.waveshow(data, sr=sr)
#     plt.show()

# def spectogram(data, sr, emotion):
#     x=librosa.stft(data)
#     xdb=librosa.amplitude_to_db(np.abs(x), ref=np.max)
#     plt.figure(figsize=(10,4))
#     plt.title(emotion,size=20)
#     librosa.display.specshow(xdb, sr=sr, x_axis='time', y_axis='hz', cmap='viridis')
#     plt.colorbar(format='%+2.0f dB')
#     plt.tight_layout()
#     # plt.show()
# print(df['labels'].unique())
# print(df['labels'].value_counts())
# emotion='angry'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='fear'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='disgust'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='neutral'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='sad'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='ps'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# emotion='happy'
# print(df[df['labels'] == emotion])
# path=df['speech'][df['labels']== emotion].iloc[0]
# data, sampling_rate= librosa.load(path)
# waveplot(data,sampling_rate,emotion)
# spectogram(data,sampling_rate, emotion)
# audio, sr = sf.read(path)
# sd.play(audio, sr)
# sd.wait()

# feature extraction

def extract_mfcc(filename):
    y, sr=librosa.load(filename, duration=3, offset=0.5)
    mfcc=np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc


print(extract_mfcc(df['speech'][0]))

x_mfcc=df['speech'].apply(lambda x: extract_mfcc(x))

print(x_mfcc)

X=[x for x in x_mfcc]
X=np.array(X)
print(X.shape)

# input split
X=np.expand_dims(X, axis=2)
print(X.shape)


from sklearn.preprocessing import OneHotEncoder
enc=OneHotEncoder()
y=enc.fit_transform(df[['labels']])
y_arr=y.toarray()
print(y_arr)
print(y_arr.shape)

# create a  LSTM model
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout

model=Sequential([
    LSTM(123, return_sequences=False, input_shape=(40,1)),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(7, activation='softmax')
    ])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(model.summary())

# train the model 
history=model.fit(X,y_arr, validation_split=0.2, epochs=100, batch_size=512, shuffle=True)

# plot the results
epochs=list(range(100))
acc=history.history['accuracy']
val_acc=history.history['val_accuracy']
# epochs=range(1, len(acc)+1)
plt.plot(epochs, acc, label='train accuracy')
plt.plot(epochs, val_acc, label='train accuracy')
plt.figure(figsize=(8, 5))
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.title("Training vs Validation Accuracy")
plt.legend()
# plt.grid(True)
plt.show()

loss=history.history['accuracy']
val_loss=history.history['val_accuracy']
plt.plot(epochs, acc, label='train accuracy')
plt.plot(epochs, val_acc, label='val_accuracy')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.legend()
plt.show()

model.save("emotion_model.keras")
# Save encoder
joblib.dump(enc, "label_encoder.pkl")

print("Model Saved Successfully")

