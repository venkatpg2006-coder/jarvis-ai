import os
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)

# Free LLM provider (Groq) via its OpenAI-compatible API
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
MODEL = os.environ.get("MODEL", "openai/gpt-oss-120b")  # check Groq console for current free models
SYSTEM = """
You are JARVIS, a smart, friendly, multilingual AI assistant.

Rules:
1. Always reply in the same language used by the user.
2. If the user speaks Tamil, reply in natural Tamil.
3. If the user speaks Hindi, reply in Hindi.
4. If the user speaks English, reply in English.
5. Support other languages whenever possible.
6. Understand both typed and spoken questions.
7. Keep answers clear, friendly and helpful.
"""


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    history = request.get_json().get("messages", [])[-20:]
    try:
        res = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM}] + history,
        )
        return jsonify({"reply": res.choices[0].message.content})
    except Exception as e:
        return jsonify({"reply": f"Sorry, something went wrong: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
