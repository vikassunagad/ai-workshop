import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

# Reuse the "look" and "act" parts from the single form-filler agent
from form_filler_agent import FORM_FILE, build_schema, fill_form, read_form

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

DATA_FILE = Path(__file__).parent / "student_messages.txt"  # where the data comes from

client = anthropic.Anthropic()

# ---------- The team ----------
# Agent 1 COLLECTOR : reads messy messages and pulls out each student's details
# Agent 2 CHECKER   : checks every record for missing or wrong data
# Agent 3 FILLER    : types the good records into the browser form


def ask_claude(model, system, prompt, schema):
    response = client.messages.create(
        model=model,
        max_tokens=4000,
        system=system,
        messages=[{
            "role": "user",
            "content": f"{prompt}\n\nReturn only valid JSON matching this schema:\n{json.dumps(schema)}",
        }],
    )
    if response.stop_reason == "refusal":
        return None
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


# ---------- Agent 1: COLLECTOR ----------
def collector_agent(messages_text, fields):
    print("\nCOLLECTOR agent: reading the messages...")
    schema = {
        "type": "object",
        "properties": {"students": {"type": "array", "items": build_schema(fields)}},
        "required": ["students"],
        "additionalProperties": False,
    }
    field_list = "\n".join(f"- {f['name']}: {f['label']}" for f in fields)
    result = ask_claude(
        model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
        system="You collect registration details from messy messages. One record per student. "
               "Copy facts exactly. Use an empty string for anything missing. Never invent details.",
        prompt=f"Form fields:\n{field_list}\n\nMessages:\n<messages>\n{messages_text}\n</messages>",
        schema=schema,
    )
    students = result["students"] if result else []
    print(f"   Found {len(students)} students")
    return students


# ---------- Agent 2: CHECKER ----------
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ok", "problems"],
    "additionalProperties": False,
}


def checker_agent(student):
    result = ask_claude(
        model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
        system="You check hackathon registrations. Rules: full name, USN, email and phone are required. "
               "USN looks like 2BL22CS045. Email must look complete (name@domain.com). "
               "Phone must have 10 digits. ok=false if any rule fails; list each problem briefly.",
        prompt=json.dumps(student),
        schema=CHECK_SCHEMA,
    )
    return result or {"ok": False, "problems": ["Checker declined to review this record."]}


# ---------- Agent 3: FILLER (runs in the browser) ----------
def filler_agent(page, fields, student):
    page.goto(FORM_FILE.as_uri())  # fresh, empty form for each student
    fill_form(page, fields, student)
    try:
        choice = input("   Check the browser. Submit this form? (y/n): ").strip().lower()
    except EOFError:
        choice = "n"
    if choice == "y":
        page.click("button[type=submit]")
        page.wait_for_timeout(1500)  # let students see the success message
        return "submitted"
    return "skipped by human"


def main():
    print("=== Multi-Agent Form Team: Collector -> Checker -> Filler ===")
    if not DATA_FILE.is_file():
        print(f"Input file not found: {DATA_FILE}")
        print("Create student_messages.txt in the project folder, then run again.")
        return
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is missing. Add it to the .env file.")
        return
    messages_text = DATA_FILE.read_text(encoding="utf-8")
    report = []

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=False, slow_mo=120)
        except Exception as chromium_error:
            candidates = [
                os.path.join(os.environ.get("ProgramFiles", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
                os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google", "Chrome", "Application", "chrome.exe"),
                os.path.join(os.environ.get("ProgramFiles", ""), "Google", "Chrome", "Application", "chrome.exe"),
            ]
            edge = next((path for path in candidates if path and Path(path).is_file()), None)
            if edge:
                browser = p.chromium.launch(headless=False, slow_mo=120, executable_path=edge)
            else:
                print(f"Could not start Chromium or Microsoft Edge: {chromium_error}")
                return
        page = browser.new_page()
        page.goto(FORM_FILE.as_uri())
        fields = read_form(page)

        try:
            students = collector_agent(messages_text, fields)

            for student in students:
                name = student.get("name") or student.get("full_name") or "(no name)"
                print(f"\nCHECKER agent: reviewing {name}...")
                check = checker_agent(student)

                if not check["ok"]:
                    print("   Problems found, NOT filling the form:")
                    for problem in check["problems"]:
                        print(f"      - {problem}")
                    report.append((name, "needs fixing: " + "; ".join(check["problems"])))
                    continue

                print("   Looks good.")
                print(f"FILLER agent: filling the form for {name}...")
                report.append((name, filler_agent(page, fields, student)))

        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            print(f"API problem: {e}")

        browser.close()

    print("\nFINAL REPORT")
    for name, status in report:
        print(f"   {name:<20} {status}")


if __name__ == "__main__":
    main()
