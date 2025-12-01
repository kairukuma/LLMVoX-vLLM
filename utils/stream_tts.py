#!/usr/bin/env python3
"""
CLI for streaming int16 audio chunks from FastAPI TTS endpoint
and saving them as a valid WAV file.
"""

import numpy as np
import requests
import wave
import io
import sys

TTS_URL = "http://0.0.0.0:5003/tts"
SAMPLE_RATE = 24000  # ADJUST based on your model's sample rate!

def stream_tts(text: str, output_file="output.wav"):
    """Send text to TTS endpoint & stream int16 PCM bytes"""

    # Send POST request with streaming enabled
    resp = requests.post(
        TTS_URL,
        json={"text": text, "stream": True},
        stream=True  # <---- GET CHUNKS IN REAL TIME
    )
    
    if resp.status_code != 200:
        print(f"Error {resp.status_code}: {resp.text}")
        return

    pcm_data = bytearray()  # Collect raw audio bytes

    print("Receiving audio chunks...")

    for chunk in resp.iter_content(chunk_size=None):
        if chunk:
            print("Received audio chunk")
            pcm_data.extend(chunk)

    audio_np = np.frombuffer(pcm_data, dtype=np.float32)
    audio_np = np.clip(audio_np, -1.0, 1.0)
    audio_int16 = (audio_np * 32767).astype(np.int16)

    print(len(audio_int16))

    # Save as WAV
    with wave.open(output_file, "wb") as wf:
        wf.setnchannels(1)        # mono
        wf.setsampwidth(2)        # int16 = 2 bytes
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())

    print(f"Saved WAV to {output_file}")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        text = " ".join(sys.argv[1:])
    else:
        text = input("Enter text for TTS: ")

    stream_tts(text, output_file="tts_out.wav")
