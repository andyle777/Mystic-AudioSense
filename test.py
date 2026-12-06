from audiosense import AudioSense
model = AudioSense()
res = model.predict(r"C:\Users\ASUS\Desktop\Major Project\docs\Seminar-2\demo\audio2.wav",time=10)
print(res)