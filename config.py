import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "unsloth/gpt-oss-20b")
API_KEY = os.getenv("OPENAI_API_KEY", "NA")