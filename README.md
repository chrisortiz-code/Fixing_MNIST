# Fixing_MNIST: Semi-Supervised Label Correction for Fashion-MNIST

Large labelled datasets contain annotation errors. This project finds likely mislabelled images in the
Fashion-MNIST training set (60,000 images, 10 classes). A sample is proposed for relabelling only when
two independent methods agree on a new label with high confidence: a feedforward neural network and
graph-based label propagation. A person then approves or rejects each proposal in a small desktop GUI,
and the pipeline writes a cleaned copy of the dataset. The original data is never overwritten.

## Method

The main pipeline is `scripts/reclassification_ssl.py`:

1. **Load data.** Reads the Fashion-MNIST training CSV and scales pixels to [0, 1].
2. **Semi-supervised split.** A random 10% of the training set (seed 42) is treated as labelled. The
   remaining 90% is treated as unlabelled, and its labels are kept hidden from both models.
3. **Neural network.** A multilayer perceptron (784 → 512 → 512 → 10, ReLU, He initialisation, SGD with
   momentum) is trained on the labelled subset only. Training adds an L1 penalty to the cross-entropy loss.
4. **Label propagation** (Zhu & Ghahramani, 2002; `scripts/SemiSL.py`). The method builds a sparse,
   symmetric k-nearest-neighbour graph over all 60,000 training images (k = 10) with RBF-kernel edge
   weights (σ = 10). Labels then spread iteratively (`Y ← D⁻¹W·Y`, with labelled rows clamped) until
   the largest change falls below 1e-6 or 50 iterations pass. The docstring explains why the
   closed-form solution is not feasible at this scale.
5. **Triage.** Each unlabelled sample falls into one of three groups:
   - **Keep.** Both models are confident (≥ 0.90) and both agree with the current label. The sample is
     kept unchanged.
   - **Review.** Both models are confident and agree with each other, but not with the current label.
     The sample becomes a relabelling proposal.
   - **Exclude.** Every other case (low confidence, or the models disagree). The sample is left out of
     the cleaned set.
6. **Human review.** A Tkinter GUI shows each proposal: the enlarged image, its current label, the
   prediction and confidence from each model, and their average confidence. Keyboard shortcuts:
   `A` approve, `R` reject, arrow keys to move back and forth.
7. **Write output.** `data/new_set/mnist_train.csv` gets the labelled subset, the kept samples and the
   approved relabelled samples.

`scripts/reclassification.py` is a simpler baseline. One network is trained on the full training set,
and any prediction with confidence ≥ 0.98 that disagrees with the current label is sent to the same
review GUI.

### Reusable model components

- `VanillaModel.py`: the baseline MLP with selectable weight initialisation (He, uniform, normal), a
  seeding helper, and a generic `train_loop` with validation-based early stopping.
- `Neural_Net.py`: extends the baseline with an L1 sparsity penalty, global magnitude-based pruning
  (binary masks applied after every optimiser step), and a sparsity report.
- `Overfitting.py`: a moving-window overfitting detector. It flags an epoch when validation error goes
  above the rolling mean plus a scaled standard deviation. The threshold is strict early in training and
  loosens over time.

Note: pruning (`NeuralNet.prune`) and the early-stopping loop (`train_loop` / `OverfitDetector`) are
included as components, but the two reclassification scripts do not call them. Both scripts train for
a fixed 30 epochs.

## Project structure

```
Fixing_MNIST/
├── scripts/
│   ├── extract_mnist.py         # Downloads Fashion-MNIST and converts it to CSV
│   ├── reclassification_ssl.py  # Main pipeline: NN + label propagation + review GUI
│   ├── reclassification.py      # Baseline: NN-only proposals + review GUI
│   ├── SemiSL.py                # Label propagation (sparse RBF kNN graph)
│   ├── VanillaModel.py          # MLP, training loop, seeding
│   ├── Neural_Net.py            # L1 regularisation and magnitude pruning
│   ├── Overfitting.py           # Moving-window overfitting detector
│   ├── visualize_dataset.py     # t-SNE + k-means interactive plot (Plotly)
│   ├── see_categories.py        # Saves one example image per class
│   └── plot_specific_img.py     # Interactive viewer for a given row
└── src/
    └── dataLoader.cpp           # Placeholder (data-point struct only)
```

`data/` and `output/` are created when the scripts run and are listed in `.gitignore`.

## Installation

The repository has no requirements file. The scripts import the following packages (the project was
developed with Python 3.12):

```bash
pip install torch numpy scipy pillow pandas matplotlib plotly scikit-learn
```

The review GUI also needs Tkinter, which ships with most Python installers (on Debian/Ubuntu:
`sudo apt install python3-tk`). The pipeline uses a CUDA GPU if one is available and otherwise falls
back to the CPU.

## Usage

Run the scripts from inside `scripts/`, because they use local imports and relative data paths:

```bash
cd scripts

# 1. Download Fashion-MNIST and write data/processed/mnist_train.csv and mnist_test.csv
#    (the files are named "mnist_*" but hold Fashion-MNIST)
python extract_mnist.py

# 2. Run the label-correction pipeline (the review GUI opens when proposals are ready)
python reclassification_ssl.py

#    or the NN-only baseline
python reclassification.py

# Optional exploration
python visualize_dataset.py   # t-SNE / k-means view of a 5,000-image sample
python see_categories.py      # output/label_examples/label_<k>.png
python plot_specific_img.py   # type e.g. "train 1234" to view a row
```

Thresholds, labelled fraction, epochs and hidden size are set in each script's `main()` function.

## Results

The repository holds no saved outputs, such as counts of flagged or approved samples, or the accuracy
of a model retrained on the corrected set. The pipeline prints its triage counts to the console when it
runs.

## Reference

X. Zhu and Z. Ghahramani. *Learning from Labeled and Unlabeled Data with Label Propagation.*
Technical Report CMU-CALD-02-107, Carnegie Mellon University, 2002.
