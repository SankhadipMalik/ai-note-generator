import os
import json
import re
import requests
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'pdf'}

# ── Ollama config ──────────────────────────────────────────
# Change OLLAMA_MODEL to any model you have pulled, e.g.:
#   ollama pull llama3
#   ollama pull mistral
#   ollama pull phi3
OLLAMA_HOST  = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'mistral')
# ──────────────────────────────────────────────────────────


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(filepath):
    """Extract text from PDF using PyPDF2."""
    try:
        import PyPDF2
        text = ""
        with open(filepath, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception:
        return None


def generate_study_notes(content: str) -> dict:
    """Send prompt to Ollama and return structured JSON notes."""

    prompt = f"""You are a study notes generator. Read the content and return ONLY a JSON object. No extra text, no markdown.

JSON format:
{{"title":"topic title","summary":"2 sentence summary","bullet_notes":["point 1","point 2","point 3","point 4","point 5"],"key_concepts":[{{"term":"term1","definition":"def1"}},{{"term":"term2","definition":"def2"}},{{"term":"term3","definition":"def3"}}],"exam_questions":[{{"question":"Q1?","hint":"hint1"}},{{"question":"Q2?","hint":"hint2"}},{{"question":"Q3?","hint":"hint3"}}]}}

Content:
{content[:2000]}"""

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.4,
                    "num_predict": 2048,
                }
            },
            timeout=300  # local models can be slow, give 2 min
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise Exception("Cannot connect to Ollama. Make sure Ollama is running: 'ollama serve'")
    except requests.exceptions.Timeout:
        raise Exception("Ollama timed out. Try a smaller/faster model like 'phi3' or 'mistral'")

    raw = response.json().get('response', '').strip()

    # Strip markdown code blocks if model adds them anyway
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)

    # Extract JSON object if there's extra text around it
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        raw = match.group(0)

    return json.loads(raw)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/status')
def status():
    """Check if Ollama is running and which model is loaded."""
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        models = [m['name'] for m in r.json().get('models', [])]
        return jsonify({
            'ollama': 'running',
            'available_models': models,
            'current_model': OLLAMA_MODEL,
            'model_ready': any(OLLAMA_MODEL in m for m in models)
        })
    except Exception as e:
        return jsonify({'ollama': 'offline', 'error': str(e)}), 503


@app.route('/generate', methods=['POST'])
def generate():
    content = ""

    # Handle PDF upload
    if 'pdf_file' in request.files and request.files['pdf_file'].filename:
        file = request.files['pdf_file']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only PDF files are allowed'}), 400

        filename = secure_filename(file.filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        content = extract_text_from_pdf(filepath)
        os.remove(filepath)

        if not content:
            return jsonify({'error': 'Could not extract text from PDF. Try pasting text instead.'}), 400

    # Handle pasted text
    elif request.form.get('text_content'):
        content = request.form.get('text_content').strip()
    else:
        return jsonify({'error': 'Please upload a PDF or paste some text.'}), 400

    if len(content) < 50:
        return jsonify({'error': 'Content is too short. Please provide more text.'}), 400

    try:
        notes = generate_study_notes(content)
        return jsonify({'success': True, 'data': notes})
    except json.JSONDecodeError:
        return jsonify({'error': 'Model returned invalid JSON. Try again or use a different model.'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    print(f"\n{'='*50}")
    print(f"  AI Study Notes Generator")
    print(f"  Ollama Host  : {OLLAMA_HOST}")
    print(f"  Model        : {OLLAMA_MODEL}")
    print(f"  App URL      : http://localhost:5000")
    print(f"{'='*50}\n")
    app.run(debug=True, port=5000)