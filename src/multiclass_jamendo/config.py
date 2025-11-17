from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

# Pfade
PATH_MELSPECS = os.getenv("PATH_MELSPECS")
TAG_PATH = os.getenv("TAG_PATH")
TAG_LIST_PATH = os.getenv("TAG_LIST_PATH")

# Hyperparameter
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
EPOCHS = int(os.getenv("EPOCHS", 100))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", 0.001))
