import os
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)

# Free LLM provider (Groq) via its OpenAI-compatible API
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
MODEL = os.environ.get("MODEL", "llama-3.3-70b-versatile")  # check Groq console for current free models
SYSTEM = "You are JARVIS, a witty, concise and helpful AI assistant. Keep answers short and clear."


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
