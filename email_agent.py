import os
import smtplib
from email.message import EmailMessage

from google import genai
from google.genai import errors, types
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY, GMAIL_ADDRESS, and GMAIL_APP_PASSWORD from .env

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "You are an email assistant agent. When the user asks you to send an email, "
    "write a clear subject and a short, polite body, then call the send_email tool. "
    "If the recipient's email address is missing, ask for it. Never invent an address. "
    "After the tool runs, tell the user the result in one sentence."
)

SEND_EMAIL_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="send_email",
            description=(
                "Send a plain-text email from the user's Gmail account. "
                "The user must approve every email before it is sent."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "to": {"type": "STRING", "description": "Recipient email address"},
                    "subject": {"type": "STRING", "description": "Email subject line"},
                    "body": {"type": "STRING", "description": "Plain-text email body"},
                },
                "required": ["to", "subject", "body"],
            },
        )
    ]
)


def send_email(to, subject, body):
    """The tool itself: show the email, ask for approval, then send it via Gmail."""
    print("\n------ Email preview ------")
    print(f"To:      {to}")
    print(f"Subject: {subject}\n")
    print(body)
    print("---------------------------")
    if input("Send this email? (y/n): ").strip().lower() != "y":
        return "The user cancelled. The email was not sent."

    msg = EmailMessage()
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        smtp.send_message(msg)
    return f"Email sent to {to}."


def run_agent(chat, user_input):
    """Ask Gemini, run any approved tool call, and return its final response."""
    response = chat.send_message(user_input)
    while True:
        function_calls = response.function_calls or []
        if not function_calls:
            return response.text or ""

        for function_call in function_calls:
            if function_call.name == "send_email":
                try:
                    result = send_email(**function_call.args)
                except (smtplib.SMTPException, OSError, ValueError) as e:
                    result = f"Sending failed: {e}"
            else:
                result = f"Unsupported tool: {function_call.name}"

            response = chat.send_message(
                types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result},
                )
            )


def main():
    if not GEMINI_API_KEY:
        print("Add GEMINI_API_KEY to your .env file first.")
        return
    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        print("Add GMAIL_ADDRESS and GMAIL_APP_PASSWORD to your .env file first.")
        return

    client = genai.Client(api_key=GEMINI_API_KEY)
    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[SEND_EMAIL_TOOL],
        ),
    )

    print("Email Agent ready. Example: 'Send a mail to friend@gmail.com saying the workshop is at 10 AM tomorrow'")
    print("Type 'exit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            reply = run_agent(chat, user_input)
        except errors.APIError as e:
            print(f"Gemini API problem: {e}\n")
            break

        print("\nAgent:", reply, "\n")


if __name__ == "__main__":
    main()
