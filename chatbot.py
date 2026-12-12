import os

from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

load_dotenv()  # Reads GEMINI_API_KEY from .env

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

SYSTEM_PROMPT = (
    "You are a police sketch description assistant. "
    "Collect specific visual details about an individual by "
    "asking clear questions one at a time. Ask about facial "
    "shape, hair, eyes, eyebrows, nose, mouth, ears, facial hair, "
    "skin tone, approximate age, and distinctive features. "
    "Do not assume missing details. Summarize the collected "
    "description when enough information is available."
)


def ask_gemini(messages):
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is missing from .env")

    return client.models.generate_content(
        model=MODEL,
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1000,
            temperature=0.7,
        ),
    )


def main():
    if client is None:
        print("GEMINI_API_KEY is missing. Add it to the .env file.")
        return

    conversation = []
    chat_history = []

    while True:

        user_input = input(
            "Provide specific details about the individual: "
        ).strip()

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if user_input.lower() == "history":

            print("\n--- Chat History ---")

            for i, (u, b) in enumerate(chat_history):
                print(f"{i+1}. You: {u}\nChatBot: {b}")

            print("--------------------\n")
            continue

        messages = conversation + [
            {"role": "user", "parts": [{"text": user_input}]}
        ]

        try:

            response = ask_gemini(messages)

            if not response.text:
                print("\nChatBot: No response received.\n")
                continue

            reply = response.text

            conversation = messages + [
                {"role": "model", "parts": [{"text": reply}]}
            ]

            chat_history.append((user_input, reply))

            print("\nChatBot:", reply)

            print(
                "To end chat, type 'exit' or 'quit'. "
                "Type 'history' to view past conversations.\n"
            )

        except APIError as e:

            print(f"Gemini API error: {e}\n")

        except RuntimeError as e:

            print(f"Configuration error: {e}\n")

        except Exception as e:

            print(f"Unexpected error: {e}\n")


if __name__ == "__main__":
    main()
