from pathlib import Path

# __file__为当前文件的目录
ROOT_DIR = Path(__file__).parent.parent

# 目录
PROCESS_DIR = ROOT_DIR / 'data' / 'processed'
RAW_DIR = ROOT_DIR / 'data' / 'raw'
LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'models'

SEQ_LEN = 32
BATCH_SIZE = 128
EMBEDDING_DIM = 128
ENCODER_HIDDEN_SIZE = 256
DECODER_HIDDEN_SIZE = 2 * ENCODER_HIDDEN_SIZE
ENCODER_LAYER = 2
LEARNING_RATE = 1e-3
EPOCHS = 30
