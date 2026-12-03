import os
import shutil
import kagglehub

from src.config import MCOCR_CSV, MCOCR_DIR, MCOCR_IMG_DIR

KAGGLE_DATASET = "domixi1989/vietnamese-receipts-mc-ocr-2021"


def main():
    print(f"Downloading Kaggle dataset: {KAGGLE_DATASET} ...")
    cache_path = kagglehub.dataset_download(KAGGLE_DATASET)

    os.makedirs(MCOCR_DIR, exist_ok=True)

    # Copy ONLY the ground-truth CSV and real receipt images (skip unused intermediate folders)
    src_csv = os.path.join(cache_path, "mcocr_train_df.csv")
    if not os.path.exists(MCOCR_CSV):
        shutil.copy2(src_csv, MCOCR_CSV)

    src_imgs = os.path.join(cache_path, "train_images", "train_images")
    if not os.path.exists(MCOCR_IMG_DIR):
        shutil.copytree(src_imgs, MCOCR_IMG_DIR)

    n_imgs = len(os.listdir(MCOCR_IMG_DIR))
    print(f"Ready: {MCOCR_CSV} + {n_imgs} real MC-OCR receipt images in {MCOCR_IMG_DIR}")


if __name__ == '__main__':
    main()
