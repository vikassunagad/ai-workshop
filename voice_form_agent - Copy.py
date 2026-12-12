import json
import os
import sys
from pathlib import Path

import anthropic
import sounddevice as sd
import speech_recognition as sr
from dotenv import load_dotenv

# Reuse the ears and mouth from the voice assistant...
from voice_assistant import listen, speak
# ...and the Excel/CSV form team
from excel_form_team import read_data, register_all, save_report

load_dotenv()

HERE = Path(__file__).parent
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

client = anthropic.Anthropic() if os.getenv("ANTHROPIC_API_KEY") else None

SYSTEM_PROMPT = (
    "You are Jarvis, a voice assistant that registers hackathon students. "
    "Detect the language used by the user and answer only in that language. "
    "If the user asks in Kannada, answer in Kannada. "
    "If the user asks in Hindi, answer in Hindi. "
    "If the user asks in English, answer in English. "
    "Use the tools to find data files, preview them, and register students. "
    "If the file is unclear, list the files first. "
    "Keep answers to 1-3 short spoken sentences. Do not use markdown or emojis."
)


# ---------- Tools (normal Python functions) ----------
def data_files():
    return sorted(f.name for f in HERE.iterdir() if f.suffix.lower() in [".csv", ".xlsx"]
                  and f.name != "registration_report.csv")


def safe_path(file_name):
    # Only allow files from this folder: the agent cannot open anything else
    name = Path(file_name).name
    if name not in data_files():
        raise ValueError(f"No data file called {name}. Available: {', '.join(data_files())}")
    return HERE / name


def list_data_files():
    return {"files": data_files()}


def preview_file(file_name):
    rows = read_data(safe_path(file_name))
    return {
        "file": file_name,
        "rows": len(rows),
        "columns": list(rows[0].keys()) if rows else [],
        "first_names": [next(iter(row.values()), "") for row in rows[:10]],
    }


def register_students(file_name):
    rows = read_data(safe_path(file_name))
    speak(f"Starting registration for {len(rows)} students. Please watch the browser.")
    report = []
    register_all(rows, report)  # Collector -> Checker -> Filler (you approve each submit)
    save_report(report)
    return {
        "submitted": [r[0] for r in report if r[1] == "submitted"],
        "needs_fixing": [f"{r[0]}: {r[2]}" for r in report if r[1] == "needs fixing"],
        "skipped": [r[0] for r in report if r[1] == "skipped by human"],
    }


TOOL_FUNCTIONS = {
    "list_data_files": list_data_files,
    "preview_file": preview_file,
    "register_students": register_students,
}

FILE_INPUT = {
    "type": "object",
    "properties": {"file_name": {"type": "string", "description": "e.g. students.xlsx"}},
    "required": ["file_name"],
    "additionalProperties": False,
}

TOOLS = [
    {"name": "list_data_files",
     "description": "List the Excel (.xlsx) and CSV files available.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "preview_file",
     "description": "Count the rows and show the columns and first names in a data file.",
     "input_schema": FILE_INPUT},
    {"name": "register_students",
     "description": "Register every student in a data file on the hackathon form. "
                    "Opens a browser; a human approves each submission.",
     "input_schema": FILE_INPUT},
]


# ---------- The agent loop ----------
def run_agent(conversation):
    if client is None:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=conversation,
        )
        conversation.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            if response.stop_reason == "refusal":
                return "Sorry, I can't help with that."
            return "".join(b.text for b in response.content if b.type == "text")

        results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  [Jarvis is using {block.name} {block.input}]")
                try:
                    output = TOOL_FUNCTIONS[block.name](**block.input)
                except Exception as e:  # tell Claude what went wrong, so it can explain
                    output = {"error": str(e)}
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(output)})
        conversation.append({"role": "user", "content": results})


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Voice Form Agent ===")
    print("Say a question in Kannada, Hindi, or English.")
    print("Say 'bye', 'stop', 'exit', 'nillisi', or 'band karo' to finish.")
    speak("Hello! Namaskara! Namaste! Tell me which file to register students from.")

    conversation = []
    while True:
        try:
            text = listen()
        except RuntimeError as error:
            speak(str(error))
            break
        except sr.RequestError:
            speak("I cannot reach the speech service. Please check the internet.")
            continue
        except sd.PortAudioError:
            print("No microphone found. Plug one in and try again.")
            break
        if not text:
            speak("Sorry, I did not catch that.")
            continue
        print(f"You said: {text}")
        if any(word in text.lower() for word in [
            "bye", "stop", "exit", "ನಿಲ್ಲಿಸಿ", "ನಿಲ್ಲು", "बंद करो", "बंद"
        ]):
            speak("Goodbye! ಧನ್ಯವಾದಗಳು! अलविदा!")
            break

        conversation.append({"role": "user", "content": text})
        try:
            reply = run_agent(conversation)
        except RuntimeError as error:
            print(str(error))
            speak(str(error))
            break
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except (anthropic.APIStatusError, anthropic.APIConnectionError):
            conversation.clear()  # start fresh after an error
            speak("Sorry, I could not reach my brain. Please try again.")
            continue
        speak(reply)


if __name__ == "__main__":
    main()
