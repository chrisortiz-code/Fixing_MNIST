import os
import struct
import urllib.request
import gzip
import csv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROC_DIR = os.path.join(DATA_DIR, "processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

URLS = {
    "train_images": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
    "train_labels": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
    "test_images":  "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
    "test_labels":  "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
}


def download(url, path):
    if not os.path.exists(path):
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)

def read_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = f.read()
        images = [
            list(data[i*rows*cols:(i+1)*rows*cols])
            for i in range(n)
        ]
    return images

def read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        labels = list(f.read())
    return labels

def write_csv(images, labels, out_path):
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"px_{i}" for i in range(28*28)]
        writer.writerow(header)
        for lbl, img in zip(labels, images):
            writer.writerow([lbl] + img)

def main():
    paths = {}
    for k, url in URLS.items():
        gz_path = os.path.join(RAW_DIR, url.split("/")[-1])
        download(url, gz_path)
        paths[k] = gz_path

    print("Extracting training set...")
    train_images = read_images(paths["train_images"])
    train_labels = read_labels(paths["train_labels"])
    write_csv(train_images, train_labels,
              os.path.join(PROC_DIR, "mnist_train.csv"))

    print("Extracting test set...")
    test_images = read_images(paths["test_images"])
    test_labels = read_labels(paths["test_labels"])
    write_csv(test_images, test_labels,
              os.path.join(PROC_DIR, "mnist_test.csv"))

    print("Done.")

if __name__ == "__main__":
    main()
