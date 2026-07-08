"""
AI-Powered FAQ Assistant — Backend Server
==========================================
"""

import os
import time
import logging
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY not found!\n"
        "Create a file named '.env' in this folder (copy .env.example) and "
        "set:  GEMINI_API_KEY=your_real_key_here\n"
        "Get a free key at: https://aistudio.google.com/app/apikey"
    )

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-2.5-flash"

app = Flask(__name__, static_folder="static")
logging.basicConfig(level=logging.INFO)

# --- IN-MEMORY SESSION TRACKERS ---
conversation_history = {}
session_tokens = {}
MAX_SESSION_TOKENS = 5000  # Set an arbitrary limit for the "quota"

@app.route("/")
def home():
    return send_from_directory("static", "index.html")

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    session_id = data.get("session_id", "default")
    creative_mode = data.get("creative_mode", True)

    if not question:
        return jsonify({"error": "Question cannot be empty."}), 400

    if len(question) > 2000:
        return jsonify({"error": "Question is too long (max 2000 characters)."}), 400

    history = conversation_history.get(session_id, [])

    try:
        contents = history + [
            types.Content(role="user", parts=[types.Part(text=question)])
        ]

        current_temp = 0.9 if creative_mode else 0.1
        start_time = time.time()

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=current_temp,
                max_output_tokens=500,
                system_instruction=(
                    "You are a helpful FAQ assistant. Answer clearly and "
                    "concisely. If you don't know something, say so honestly."
                ),
            ),
        )

        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        answer = response.text or "Sorry, I couldn't generate a response."

        # --- TOKEN QUOTA MATH ---
        try:
            used_tokens = response.usage_metadata.total_token_count
        except AttributeError:
            used_tokens = 50 # Fallback if metadata isn't returned

        current_usage = session_tokens.get(session_id, 0) + used_tokens
        session_tokens[session_id] = current_usage
        
        # Calculate percentage (preventing negative numbers if they exceed it)
        token_percentage = max(0, int(100 - (current_usage / MAX_SESSION_TOKENS * 100)))

        history.append(types.Content(role="user", parts=[types.Part(text=question)]))
        history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
        conversation_history[session_id] = history[-10:]

        return jsonify({
            "answer": answer,
            "latency_ms": latency_ms,
            "token_percentage": token_percentage
        })

    except Exception as e:
        app.logger.error(f"Gemini API error: {e}")
        return jsonify({"error": "Something went wrong talking to the AI. Please try again."}), 500

@app.route("/api/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "default")
    
    # Clear both history and token count for this session
    conversation_history.pop(session_id, None)
    session_tokens.pop(session_id, None)
    
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    print("\n🚀 FAQ Assistant server running at: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)