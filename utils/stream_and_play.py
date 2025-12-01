#!/usr/bin/env python3
"""
Stream int16 PCM audio from FastAPI TTS endpoint,
play it live with PyAudio, and save a final WAV file.
"""

import queue
import threading
import time
import numpy as np
import requests
import wave
import sys
import pyaudio

TTS_URL = "http://0.0.0.0:5003/tts"   # CHANGE if needed
SAMPLE_RATE = 24000                   # MUST MATCH YOUR TTS MODEL
CHANNELS = 1
SAMPLE_WIDTH = 2                     # int16 = 2 bytes

CHUNK_SIZE = 2048

def stream_and_play(text: str, output_file="tts_live.wav"):

    start=time.time()
    audio_queue = queue.Queue()

    def stream_audio():
    # Start request
        print("Connecting to TTS endpoint...")
        resp = requests.post(
            TTS_URL,
            json={"text": text, "stream": True},
            stream=True
        )

        if resp.status_code != 200:
            print(f"Error {resp.status_code}: {resp.text}")
            return

        print("Streaming audio...")

        try:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    
                    # audio_np = np.frombuffer(chunk, dtype=np.float32)

                    # print(f"Got chunk at {time.time()-start}, length: {len(chunk)}")
                    audio_queue.put(chunk, timeout=1)

                    # audio_np = np.frombuffer(chunk, dtype=np.float32)
                    # audio_np = np.clip(audio_np, -1.0, 1.0)
                    # audio_int16 = (audio_np * 32767).astype(np.int16)
                    
                    # stream.write(audio_int16.tobytes())
        finally:
            # Signal the end of streaming
            audio_queue.put(None)

    def play_audio():
        p = pyaudio.PyAudio()

        try:
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                frames_per_buffer=2048,
                output=True,
            )

            while True:
                chunk = audio_queue.get()

                if chunk is None:
                    print("End of streaming.")
                    break  # End of streaming
                if not chunk:
                    print("Received an empty chunk. Skipping.")
                    continue  # Skip empty chunks

                try:
                    stream.write(chunk)
                except Exception as e:
                    print(f"Error during playback: {e}")
                    break

        finally:
            # Cleanup audio playback
            stream.stop_stream()
            stream.close()
            p.terminate()

    
    stream_thread = threading.Thread(target=stream_audio, daemon=True)
    play_thread = threading.Thread(target=play_audio, daemon=True)

    stream_thread.start()
    play_thread.start()

    # Wait for both threads to finish
    stream_thread.join()
    play_thread.join()
    
    print("✔ Playback finished.")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        text = " ".join(sys.argv[1:])
    else:
        text = input("Enter text for TTS: ")

    stream_and_play(text)
