import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -------- CONFIG --------
DATA_DIR = "../data/processed"
IMAGE_SIZE = 28

# Set to None if using digit MNIST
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


def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path)


def show_image(df, csv_name, row_id):
    row = df.iloc[row_id]
    label = int(row["label"])
    pixels = row.iloc[1:].values.astype(np.uint8)
    image = pixels.reshape(IMAGE_SIZE, IMAGE_SIZE)

    title = (
        f"Label {label}: {LABEL_NAMES[label]}"
        if LABEL_NAMES
        else f"Digit {label}"
    )

    plt.figure(figsize=(4, 4))
    plt.imshow(image, cmap="gray")
    plt.title(f"{title}\n{csv_name} | row {row_id}")
    plt.axis("off")
    plt.show(block=False)
    plt.pause(0.001)


def main():
    print("Loading datasets...")
    datasets = {
        "train": load_csv("mnist_train.csv"),
        "test": load_csv("mnist_test.csv"),
    }

    print("\nInteractive MNIST Viewer")
    print("Commands:")
    print("  train <row_id>")
    print("  test  <row_id>")
    print("  q     (quit)\n")

    fig_open = False

    while True:
        cmd = input(">> ").strip().lower()

        if cmd in {"q", "quit", "exit"}:
            break

        try:
            name, row_str = cmd.split()
            row_id = int(row_str)

            if name not in datasets:
                print("Invalid dataset. Use 'train' or 'test'.")
                continue

            if fig_open:
                plt.close("all")

            show_image(datasets[name], f"mnist_{name}.csv", row_id)
            fig_open = True

        except ValueError:
            print("Invalid input. Format: train 1234")
        except IndexError:
            print("Row index out of range.")
        except Exception as e:
            print(f"Error: {e}")

    plt.close("all")
    print("Exiting viewer.")


if __name__ == "__main__":
    main()
