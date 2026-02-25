import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -------- CONFIG --------
CSV_PATH = "../data/processed/mnist_train.csv"
OUT_DIR = "../output/label_examples"
IMAGE_SIZE = 28

# Use this ONLY if Fashion-MNIST
LABEL_NAMES = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}
# For digit MNIST, set: LABEL_NAMES = None

os.makedirs(OUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(CSV_PATH)

    for label in sorted(df["label"].unique()):
        row = df[df["label"] == label].iloc[0]

        pixels = row.iloc[1:].values.astype(np.uint8)
        image = pixels.reshape(IMAGE_SIZE, IMAGE_SIZE)

        title = (
            f"Label {label}: {LABEL_NAMES[label]}"
            if LABEL_NAMES
            else f"Digit {label}"
        )

        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")

        out_path = os.path.join(OUT_DIR, f"label_{label}.png")
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()

        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
