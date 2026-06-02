import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
LOG_DIR = os.path.join(BASE_DIR, "logs")

PRETRAINED_MODEL = "bert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SEED = 42

NUM_SAMPLES = 25000
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
INFERENCE_BATCH_SIZE = 16
MAX_QUEUE_WAIT = 0.05
