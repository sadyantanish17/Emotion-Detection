import sounddevice as sd
import soundfile as sf
from datetime import datetime
SAMPLE_RATE=22050
DURATION=3
import os

# Folder where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# recordings folder inside emotion_detection_from_speech
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")

os.makedirs(RECORDINGS_DIR, exist_ok=True)
# os.makedirs("recordings", exist_ok=True)
def record_audio():
    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(
        RECORDINGS_DIR,
        f"recording_{timestamp}.wav")
    print("speak now......")

    audio=sd.rec(
        int(DURATION*SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    sf.write(filename, audio, SAMPLE_RATE)

    print("Recording saved.",filename)
    return filename

if __name__=="__main__":
    record_audio()







# # import pyttsx3
# # import speech_recognition as sr
# # import webbro

# # pyrefly: ignore [missing-import]
# import pyttsx3
# # pyrefly: ignore [missing-import]
# import speech_recognition as sr
# import webbrowser
# import datetime
# import os
# engine = pyttsx3.init()
# voices = engine.getProperty('voices')
# engine.setProperty('voice', voices[0].id)
# engine.setProperty("rate", 150)                                     
# def speak(audio):
#     engine.say(audio)
#     engine.runAndWait()
# def command():
#     r = sr.Recognizer()
#     with sr.Microphone() as source:
#         print("Listening...")
#         try:
#             r.adjust_for_ambient_noise(source, duration=1)  
#             audio = r.listen(source)
#             content = r.recognize_google(audio, language='en-in')
#             print("You said: " + content)
#             return content.lower()
#         except sr.UnknownValueError:
#             print("Sorry, I didn't catch that.")
#             return ""
#         except Exception as e:
#             print(f"Error: {e}")
#             return ""
