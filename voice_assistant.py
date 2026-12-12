import asyncio
import os
import tempfile
from pathlib import Path

import anthropic
import edge_tts
import pygame
import pyttsx3
import sounddevice as sd
import speech_recognition as sr
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
LISTEN_SECONDS = 5
SAMPLE_RATE = 16000
LANGUAGE = "kn-IN"

client = anthropic.Anthropic() if os.getenv("ANTHROPIC_API_KEY") else None
recognizer = sr.Recognizer()

SYSTEM_PROMPT = (
    "You are Jarvis, a friendly Kannada voice assistant for engineering students. "
    "Reply only in clear Kannada. Your answer will be read aloud, so use 1-3 short "
    "sentences, no bullet points, no markdown, no emojis, and no code."
)


def listen():
    try:
        input("\nPress Enter and speak...")
    except EOFError:
        raise RuntimeError("No interactive terminal input is available.")

    print(f"Listening for {LISTEN_SECONDS} seconds...")

    try:
        audio = sd.rec(
            int(LISTEN_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
        )
        sd.wait()
    except (sd.PortAudioError, ImportError) as error:
        raise sd.PortAudioError(f"Microphone recording failed: {error}")

    audio_data = sr.AudioData(audio.tobytes(), SAMPLE_RATE, 2)

    for language in ("kn-IN", "hi-IN", "en-IN"):
        try:
            return recognizer.recognize_google(audio_data, language=language)
        except sr.UnknownValueError:
            continue
    return None


def think(conversation):
    if client is None:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")

    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=conversation,
    )

    if response.stop_reason == "refusal":
        return "ಕ್ಷಮಿಸಿ, ನಾನು ಅದಕ್ಕೆ ಸಹಾಯ ಮಾಡಲು ಸಾಧ್ಯವಿಲ್ಲ."

    return "".join(
        block.text
        for block in response.content
        if block.type == "text"
    )


def detect_speech_language(text):
    if any("\u0900" <= char <= "\u097f" for char in text):
        return "hi-IN", "hi-IN-SwaraNeural"
    if any("\u0c80" <= char <= "\u0cff" for char in text):
        return "kn-IN", "kn-IN-SapnaNeural"
    return "en-IN", "en-IN-NeerjaNeural"


def speak(text):
    print("Jarvis is speaking the response...")

    mp3_file = Path(tempfile.gettempdir()) / f"jarvis_{os.getpid()}.mp3"

    try:
        _language_code, voice_name = detect_speech_language(text)

        async def generate_audio():
            communicate = edge_tts.Communicate(text, voice_name)
            await communicate.save(str(mp3_file))

        asyncio.run(generate_audio())

        pygame.mixer.init()
        pygame.mixer.music.load(str(mp3_file))
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

        pygame.mixer.quit()
    except Exception as error:
        print(f"Kannada neural voice unavailable: {error}")

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as fallback_error:
            print(f"Text-to-speech unavailable: {fallback_error}")
    finally:
        if mp3_file.exists():
            mp3_file.unlink(missing_ok=True)


def main():
    print("=== Voice Assistant (Jarvis) ===")

    if client is None:
        print("ANTHROPIC_API_KEY is missing. Add it to the .env file.")
        return

    try:
        devices = sd.query_devices()
        if not devices:
            print("No audio devices found.")
            return
    except Exception as error:
        print(f"Could not access the microphone: {error}")
        return

    print("Say 'hogu', 'bye', 'stop', or 'nillu' to finish.")

    conversation = []
    speak("ನಮಸ್ಕಾರ! ನಾನು ಜಾರ್ವಿಸ್. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?")

    while True:
        try:
            text = listen()
        except sr.RequestError:
            speak("Speech service unavailable. Please check your internet connection.")
            continue
        except sd.PortAudioError as error:
            print(str(error))
            break
        except RuntimeError as error:
            print(str(error))
            break

        if not text:
            speak("ನನಗೆ ಕೇಳಿಸಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಮಾತನಾಡಿ.")
            continue

        recognized_text = text.encode("ascii", "backslashreplace").decode("ascii")
        print(f"You said: {recognized_text}")

        if any(
            word in text.lower()
            for word in ["bye", "stop", "exit", "ಹೋಗು", "ನಿಲ್ಲು", "ಮುಕ್ತಾಯ"]
        ):
            speak("ಹೋಗಿ ಬನ್ನಿ! ನಿಮ್ಮ ಅಧ್ಯಯನಕ್ಕೆ ತುಂಬಾ ಶುಭವಾಗಲಿ.")
            break

        conversation.append({"role": "user", "content": text})

        try:
            reply = think(conversation)
        except RuntimeError as error:
            print(str(error))
            break
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except anthropic.APIStatusError as error:
            print(f"API error {error.status_code}: {error.message}")
            conversation.pop()
            continue
        except anthropic.APIConnectionError:
            conversation.pop()
            speak("ನನ್ನನ್ನು ಸಂಪರ್ಕಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.")
            continue

        conversation.append({"role": "assistant", "content": reply})
        speak(reply)


if __name__ == "__main__":
    main()
