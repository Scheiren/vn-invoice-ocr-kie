import os
import random
import numpy as np
import torch

# Global config constants
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
REC_IMG_SIZE = (32, 256)
FIELD_NAMES = ['seller', 'address', 'timestamp', 'total']

# Project paths (real Kaggle MC-OCR 2021 data via scripts/download_mcocr.py)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MCOCR_DIR = os.path.join(BASE_DIR, 'data', 'mcocr')
MCOCR_CSV = os.path.join(MCOCR_DIR, 'mcocr_train_df.csv')
MCOCR_IMG_DIR = os.path.join(MCOCR_DIR, 'images')

WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
ONNX_DIR = os.path.join(WEIGHTS_DIR, 'onnx')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

VIETOCR_ONNX_PATH = os.path.join(ONNX_DIR, 'vietocr_cnn.onnx')
VIETOCR_CFG_PATH = os.path.join(WEIGHTS_DIR, 'vietocr_vgg_seq2seq.yml')


def set_seed(sd=SEED):
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(sd)
