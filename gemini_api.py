import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()  # reads GEMINI_API_KEY from the .env file

# Automatically picks up GEMINI_API_KEY from the environment
client = genai.Client()

MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.5-flash-lite"

# Other available models:
# MODEL = "gemini-2.5-pro"

SYSTEM_PROMPT = (
    "You are a police sketch artist. You need to collect specific details "
    "about this individual being sketched"
)


def ask_gemini(chat_session, user_input):
    """Send a message using the active chat session, with a model fallback."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=1000,
    )
    try:
        return chat_session.send_message(user_input, config=config)
    except APIError as e:
        # Retry on a fallback model if the primary model fails or blocks the request
        if e.code in (429, 500, 503):
            return client.models.generate_content(
                model=FALLBACK_MODEL,
                contents=chat_session.get_history() + [user_input],
                config=config,
            )
        raise


def main():
    # client.chats.create automatically manages multi-turn conversation history
    chat = client.chats.create(model=MODEL)
    chat_history = []  # used by the 'history' command

    while True:
        user_input = input("Provide specific details about the individual: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if user_input.lower() == "history":
            print("\n--- Chat History ---")
            for i, (u, b) in enumerate(chat_history):
                print(f"{i+1}. You: {u}\n ChatBot: {b}")
            print("--------------\n")
            continue

        try:
            response = ask_gemini(chat, user_input)
        except APIError as e:
            if e.code in (400, 401, 403) and "API_KEY" in str(e).upper():
                print("Invalid API key. Check GEMINI_API_KEY in your .env file.")
                break
            print(f"API error {e.code}: {e.message}\n")
            continue
        except Exception as e:
            print(f"Connection or unexpected error: {e}\n")
            continue

        # Check if the response was blocked by safety filters or returned empty
        if not response.text:
            print("\nChatBot: Sorry, I can't help with that request.\n")
            continue

        reply = response.text
        chat_history.append((user_input, reply))

        print("\nChatBot:", reply)
        print("To end chat, please type 'exit' or 'quit'. Type 'history' to view past conversations.\n")


if __name__ == "__main__":
    main()