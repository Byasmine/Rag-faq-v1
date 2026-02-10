from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import os
from routes.agents import agents_bp

load_dotenv()

app = Flask(__name__, static_folder="views", static_url_path="")
CORS(app)

# Register blueprint BEFORE running app
app.register_blueprint(agents_bp, url_prefix="/api/agents")


@app.route("/")
def index():
    """Serve the main chat interface"""
    try:
        return send_from_directory("views", "index.html")
    except Exception as e:
        print(f"Error serving index.html: {e}")
        return {"error": "Could not load chat interface"}, 500


@app.route("/health")
def health():
    """Health check endpoint"""
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    print(f"Starting server on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
