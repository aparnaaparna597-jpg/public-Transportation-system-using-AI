
import wave
import math
import struct
import os

os.makedirs("static/sounds", exist_ok=True)

filename = "static/sounds/alert.wav"

sample_rate = 44100
duration = 0.35
frequency = 1000

with wave.open(filename, "w") as sound:
    sound.setnchannels(1)
    sound.setsampwidth(2)
    sound.setframerate(sample_rate)

    for i in range(int(sample_rate * duration)):
        value = int(
            16000 * math.sin(
                2 * math.pi * frequency * i / sample_rate
            )
        )
        sound.writeframesraw(struct.pack("<h", value))

print("Alert sound created successfully!")
