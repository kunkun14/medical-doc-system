import os
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL_TYPE = os.getenv('MODEL_TYPE', 'mock')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY', '')
OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')

TEMPLATES_DIR = 'templates'
DATA_DIR = 'data'

class Config:
    DEBUG = True
    HOST = '0.0.0.0'
    PORT = 8000
