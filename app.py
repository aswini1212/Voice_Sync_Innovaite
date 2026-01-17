from flask import Flask, request, jsonify, render_template, redirect, url_for, send_from_directory
import os
from flask_cors import CORS  
from gtts import gTTS  
from google import genai 
from google.genai import types
from dotenv import load_dotenv

# ------------------- Setup -------------------
load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app, resources={r"/*": {"origins": "*"}})

# Gemini client
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing in the .env file")

client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version='v1'))

# Supabase (optional for your app)
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# Audio folder
AUDIO_FOLDER = "static/audio"
os.makedirs(AUDIO_FOLDER, exist_ok=True)

# ------------------- LLM Stutter Correction -------------------
# ------------------- LLM Stutter Correction + Coaching -------------------

# ------------------- Logic Functions -------------------

def normalize_speech(user_text):
    """
    Normalizes stuttered speech using Gemini.
    Removes repetitions, blocks, and fillers.
    Returns: Cleaned text.
    """
    if not user_text:
        return ""
        
    stutter_prompt = (
        "Task: Normalize stuttered speech.\n"
        "Rules:\n"
        "- Remove repetitions, blocks, fillers.\n"
        "- Preserve original meaning.\n"
        "- Do NOT add new words.\n"
        "- Do NOT respond conversationally.\n"
        "- Output ONLY the corrected text.\n\n"
        f"Input:\n{user_text}\n\n"
        "Corrected text:"
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[{"role": "user", "parts": [{"text": stutter_prompt}]}]
        )
        return response.text.strip()
    except Exception as e:
        print("GEMINI ERROR (Normalization):", e)
        return user_text  # Fallback to original text

def generate_therapist_response(user_text, scenario="general", resume_text=""):
    """
    Generates a response based on the scenario and user text.
    """
    system_instruction = ""
    
    if scenario == "job_interview":
        system_instruction = (
            "You are an experienced and professional Hiring Manager conducting a job interview. "
            "Your goal is to assess the candidate's fit while maintaining a professional yet encouraging tone. "
            "Ask one clear, relevant question at a time. "
            "If the candidate gives a short answer, ask a follow-up. "
            "If they answer well, acknowledge it briefly and move to the next topic. "
            "Limit your response to 2-3 sentences."
        )
        if resume_text:
            system_instruction += f"\n\nContext from Candidate's Resume:\n{resume_text}\n"
            system_instruction += "Tailor your questions specifically to the experience, skills, and projects listed in the resume."
            
    elif scenario == "ordering_coffee":
        system_instruction = (
            "You are a friendly and energetic Barista at a popular coffee shop. "
            "Your goal is to take the customer's order efficiently while being warm. "
            "Ask clarifying questions if the order is vague (e.g., 'size?', 'hot or iced?'). "
            "Use casual language. Keep responses short (1-2 sentences)."
        )
        
    elif scenario == "public_speaking":
        system_instruction = (
            "You are a supportive Public Speaking Coach and an active audience member. "
            "Your goal is to help the user practice their speech delivery. "
            "After the user speaks, provide one specific positive piece of feedback and one gentle suggestion. "
            "Then, ask a relevant follow-up question to help them expand on their topic. "
            "Keep your tone encouraging. Limit response to 2-3 sentences."
        )
        
    else: # General / Speech Therapy
        system_instruction = (
            "You are Voice Sync, a speech therapist chatbot. "
            "Correct their stuttered speech (implicitly during understanding) and appreciate them if they speak fluently. "
            "Be supportive and encouraging. "
            "Keep response to 2 sentences."
        )

    try:
        # Construct the prompt
        full_prompt = f"{system_instruction}\n\nUser: {user_text}\nAI:"
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[{"role": "user", "parts": [{"text": full_prompt}]}]
        )
        return response.text.strip()
    except Exception as e:
        print("GEMINI ERROR (Response):", e)
        return "⚠️ I'm having trouble connecting right now. Please try again."


# ------------------- Routes -------------------

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/config')
def get_config():
    return jsonify({"SUPABASE_URL": SUPABASE_URL, "SUPABASE_KEY": SUPABASE_KEY})

# ------------------- Text → LLM Correction → Audio -------------------


# ------------------- Text → LLM Correction → Audio -------------------

@app.route('/process_text_llm', methods=['POST'])
def process_text_llm():
    data = request.get_json()
    user_text = data.get("text", "").strip()
    # "lang" parameter might be useful later, but for now normalization is English-centric in prompt, 
    # though Gemini handles others well.
    if not user_text:
        return jsonify({"error": "No text provided"}), 400

    corrected_text = normalize_speech(user_text)
    return jsonify({"corrected_text": corrected_text})

@app.route('/generate_audio', methods=['POST'])
def generate_audio():
    data = request.get_json()
    text = data.get("text", "").strip()
    lang = "ml" if data.get("lang") == "mal" else "en"
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    try:
        tts = gTTS(text=text, lang=lang)
        audio_filename = f"{lang}_speech.mp3"
        audio_path = os.path.join(AUDIO_FOLDER, audio_filename)
        tts.save(audio_path)
        return jsonify({'audio_url': f"/static/audio/{audio_filename}"})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/static/audio/<filename>')
def serve_audio(filename):
    return send_from_directory(AUDIO_FOLDER, filename)

# ------------------- Chatbot Endpoints -------------------

@app.route("/get", methods=["POST"])
def chatbot_response():
    try:
        data = request.get_json()
        user_message = data.get("msg", "").strip()
        scenario = data.get("scenario", "general").lower()
        resume_text = data.get("resume_text", "")
        
        # 1. Normalize Speech
        cleaned_text = normalize_speech(user_message)
        
        # 2. Generate Response
        bot_response = generate_therapist_response(cleaned_text, scenario, resume_text)

        return jsonify({"response": bot_response})
    except Exception as e:
        print(f"Server Error (Chatbot): {e}")
        return jsonify({"response": f"⚠️ Connection Error: {str(e)}"}), 500

@app.route("/getmal", methods=["POST"])
def chatbot_response2():
    try:
        data = request.get_json()
        user_message = data.get("msg", "").strip()
        if not user_message:
            return jsonify({"response": "⚠️ Please enter a message."}), 400

        # Normalization (Malayalam prompt could be different, but using generic for now)
        # We might need a Malayalam-specific normalizer if the english prompt fails.
        # But Gemini is good. Let's stick with the generic one or pass a prompt hint.
        # For now, simplistic approach:
        cleaned_text = normalize_speech(user_message)

        therapist_prompt = (
            "Strictly speak in Malayalam. You are Voice Sync, a speech therapist chatbot. "
            "Correct their stuttered speech (implicitly) and appreciate them if they speak fluently. "
            "Be supportive. Keep responses 2-3 sentences."
        )
        
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[{"role": "user", "parts": [{"text": f"{therapist_prompt}\nUser: {cleaned_text}\nAI:"}]}]
            )
            bot_response = response.text.strip()
        except:
             bot_response = "ക്ഷമിക്കണം, എനിക്ക് ഇപ്പോൾ മറുപടി നൽകാൻ കഴിയുന്നില്ല."

        return jsonify({"response": bot_response})
    except Exception as e:
        return jsonify({"response": f"⚠️ Error processing request: {str(e)}"}), 500

# ------------------- Resume Upload -------------------

@app.route('/upload_resume', methods=['POST'])
def upload_resume():
    try:
        if 'resume' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        file = request.files['resume']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        text = ""
        if file.filename.endswith('.pdf'):
            from pypdf import PdfReader
            reader = PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        else:
            text = file.read().decode('utf-8', errors='ignore')
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ------------------- Other Page Routes -------------------
@app.route('/index.html')
def index_page(): return render_template('index.html')
@app.route('/index1.html')
def index1_page(): return render_template('index1.html')
@app.route('/signup.html')
def signup_page(): return render_template('signup.html')
@app.route('/login.html')
def login_page(): return render_template('login.html')
@app.route('/logout.html')
def logout_page(): return render_template('logout.html')
@app.route('/sel_page.html')
def select_language(): return render_template('sel_page.html')
@app.route('/index2.html')
def eng_index2(): return render_template('index2.html')
@app.route('/index3.html')
def eng_index3(): return render_template('index3.html')
@app.route('/mal_index2.html')
def mal_index2(): return render_template('mal_index2.html')
@app.route('/mal_index3.html')
def mal_index3(): return render_template('mal_index3.html')
@app.route('/chatbotmal.html')
def chatbot_mal_html(): return render_template('chatbotmal.html')
@app.route('/faq.html')
def faq(): return render_template('faq.html')
@app.route('/dashboard.html')
def dashboard_page(): return render_template('dashboard.html')
@app.route('/practice_mode.html')
def practice_mode(): return render_template('practice_mode.html')
@app.route("/chatbot.html")
def chatbot_page(): return render_template("chatbot.html")

# ------------------- Run App -------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(debug=True, port=port)
