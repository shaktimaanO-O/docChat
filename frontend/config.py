import os
from dotenv import load_dotenv

def load_frontend_config():
    """
    Loads environment variables relevant to the frontend from the .env file.
    Assumes .env is in the project root (one level up from frontend/).
    """
    load_dotenv()
    hosted = os.getenv("DOCCHAT_SESSION_ISOLATION") == "1"
    return {
        "FASTAPI_BASE_URL": os.getenv("FASTAPI_BASE_URL", "http://localhost:8000"),
        "SESSION_ISOLATION": hosted,
        "WEB_SEARCH_AVAILABLE": not hosted or bool(os.getenv("TAVILY_API_KEY")),
    }

# Load config once when the module is imported
FRONTEND_CONFIG = load_frontend_config()