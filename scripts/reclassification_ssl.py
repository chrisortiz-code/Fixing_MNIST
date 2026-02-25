"""
Semi-Supervised Reclassification Framework with Label Propagation

This framework combines:
  1. Neural network predictions (deep learning)
  2. Label propagation (graph-based SSL from SemiSL.py)
  3. Human-in-the-loop validation (GUI)

Pipeline:
  - Train neural network on labeled subset
  - Run label propagation on unlabeled subset
  - Find high-confidence agreements where both methods disagree with current label
  - Present discrepancies in GUI for manual review
  - Apply approved changes to dataset

FashionMNIST Labels:
    0: T-shirt/top,  1: Trouser,    2: Pullover,  3: Dress,      4: Coat
    5: Sandal,       6: Shirt,      7: Sneaker,   8: Bag,        9: Ankle boot
"""

import os
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from Neural_Net import NeuralNet
from VanillaModel import set_seed
from SemiSL import LabelPropagation

# FashionMNIST class names
CLASS_NAMES = {
    0: "T-shirt/top", 1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",
    5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle boot"
}


class SSLProposal:
    """
    Stores a reclassification proposal with both neural net and label propagation evidence.
    """
    def __init__(self, index, image, old_label, nn_label, nn_confidence,
                 lp_label, lp_confidence, dataset_type):
        self.index = index
        self.image = image  # 28x28 numpy array
        self.old_label = old_label
        self.nn_label = nn_label  # Neural network prediction
        self.nn_confidence = nn_confidence
        self.lp_label = lp_label  # Label propagation prediction
        self.lp_confidence = lp_confidence
        self.dataset_type = dataset_type  # 'train' or 'test'
        self.approved = None  # None = pending, True = approved, False = rejected

        # Determine consensus
        self.agreement = (nn_label == lp_label)
        self.new_label = nn_label if self.agreement else None

    @property
    def consensus_confidence(self):
        """Average confidence when both methods agree."""
        if self.agreement:
            return (self.nn_confidence + self.lp_confidence) / 2.0
        return 0.0


class SSLReviewGUI:
    """Interactive GUI for reviewing SSL reclassification proposals."""

    def __init__(self, proposals):
        self.proposals = proposals
        self.current_idx = 0
        self.approved_count = 0
        self.rejected_count = 0

        self.root = tk.Tk()
        self.root.title("SSL Reclassification Review (Neural Net + Label Propagation)")
        self.root.geometry("700x800")

        self._setup_ui()
        self._show_current_proposal()

    def _setup_ui(self):
        """Create the GUI layout."""
        # Progress bar
        progress_frame = ttk.Frame(self.root, padding="10")
        progress_frame.pack(fill=tk.X)

        self.progress_label = ttk.Label(progress_frame, text="", font=("Arial", 10))
        self.progress_label.pack()

        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=5)

        # Image display
        image_frame = ttk.Frame(self.root, padding="10")
        image_frame.pack()

        self.image_label = ttk.Label(image_frame)
        self.image_label.pack()

        # Current label
        current_frame = ttk.LabelFrame(self.root, text="Current Label", padding="10")
        current_frame.pack(fill=tk.X, padx=10, pady=5)

        self.old_label_text = ttk.Label(current_frame, text="", font=("Arial", 12, "bold"))
        self.old_label_text.pack()

        # Evidence panel
        evidence_frame = ttk.LabelFrame(self.root, text="SSL Evidence", padding="10")
        evidence_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Neural Network prediction
        nn_frame = ttk.Frame(evidence_frame)
        nn_frame.pack(fill=tk.X, pady=5)
        ttk.Label(nn_frame, text="🧠 Neural Network:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.nn_text = ttk.Label(nn_frame, text="", font=("Arial", 10))
        self.nn_text.pack(anchor=tk.W, padx=20)

        # Label Propagation prediction
        lp_frame = ttk.Frame(evidence_frame)
        lp_frame.pack(fill=tk.X, pady=5)
        ttk.Label(lp_frame, text="🔗 Label Propagation:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.lp_text = ttk.Label(lp_frame, text="", font=("Arial", 10))
        self.lp_text.pack(anchor=tk.W, padx=20)

        # Consensus
        ttk.Separator(evidence_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        self.consensus_text = ttk.Label(evidence_frame, text="", font=("Arial", 11, "bold"))
        self.consensus_text.pack(pady=5)

        # Dataset info
        self.dataset_text = ttk.Label(self.root, text="", font=("Arial", 9),
                                      foreground="gray")
        self.dataset_text.pack()

        # Decision buttons
        button_frame = ttk.Frame(self.root, padding="10")
        button_frame.pack(fill=tk.X)

        ttk.Button(button_frame, text="✓ Approve (A)",
                   command=self._approve, style="Approve.TButton").pack(
                       side=tk.LEFT, expand=True, fill=tk.X, padx=5)
        ttk.Button(button_frame, text="✗ Reject (R)",
                   command=self._reject, style="Reject.TButton").pack(
                       side=tk.LEFT, expand=True, fill=tk.X, padx=5)

        # Stats panel
        stats_frame = ttk.Frame(self.root, padding="10")
        stats_frame.pack(fill=tk.X)

        self.stats_label = ttk.Label(stats_frame, text="", font=("Arial", 9),
                                     foreground="blue")
        self.stats_label.pack()

        # Keyboard bindings
        self.root.bind('a', lambda e: self._approve())
        self.root.bind('r', lambda e: self._reject())
        self.root.bind('<Left>', lambda e: self._previous())
        self.root.bind('<Right>', lambda e: self._next())

        # Style
        style = ttk.Style()
        style.configure("Approve.TButton", foreground="green")
        style.configure("Reject.TButton", foreground="red")

    def _show_current_proposal(self):
        """Display the current proposal in the GUI."""
        if self.current_idx >= len(self.proposals):
            self._finish()
            return

        p = self.proposals[self.current_idx]

        # Update progress
        progress_text = f"Proposal {self.current_idx + 1} of {len(self.proposals)}"
        self.progress_label.config(text=progress_text)
        self.progress_bar['maximum'] = len(self.proposals)
        self.progress_bar['value'] = self.current_idx + 1

        # Display image (scale up for visibility)
        img_array = p.image.reshape(28, 28)
        img_array = (img_array * 255).astype(np.uint8)
        img = Image.fromarray(img_array, mode='L')
        img = img.resize((280, 280), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo)
        self.image_label.image = photo

        # Current label
        old_text = f"{p.old_label} - {CLASS_NAMES[p.old_label]}"
        self.old_label_text.config(text=old_text)

        # Neural network evidence
        nn_text = f"Predicts: {p.nn_label} ({CLASS_NAMES[p.nn_label]}) | Confidence: {p.nn_confidence:.1%}"
        self.nn_text.config(text=nn_text)

        # Label propagation evidence
        lp_text = f"Predicts: {p.lp_label} ({CLASS_NAMES[p.lp_label]}) | Confidence: {p.lp_confidence:.1%}"
        self.lp_text.config(text=lp_text)

        # Consensus
        if p.agreement:
            consensus_text = (f"✓ CONSENSUS: Both agree on {p.new_label} ({CLASS_NAMES[p.new_label]}) "
                            f"| Avg Confidence: {p.consensus_confidence:.1%}")
            self.consensus_text.config(text=consensus_text, foreground="green")
        else:
            consensus_text = (f"⚠ DISAGREEMENT: NN says {p.nn_label}, "
                            f"LP says {p.lp_label}")
            self.consensus_text.config(text=consensus_text, foreground="orange")

        # Dataset info
        dataset_text = f"Dataset: {p.dataset_type.upper()} | Index: {p.index}"
        self.dataset_text.config(text=dataset_text)

        # Update stats
        stats_text = f"Approved: {self.approved_count} | Rejected: {self.rejected_count}"
        self.stats_label.config(text=stats_text)

    def _approve(self):
        """Approve the current reclassification."""
        if self.current_idx < len(self.proposals):
            self.proposals[self.current_idx].approved = True
            self.approved_count += 1
            self.current_idx += 1
            self._show_current_proposal()

    def _reject(self):
        """Reject the current reclassification."""
        if self.current_idx < len(self.proposals):
            self.proposals[self.current_idx].approved = False
            self.rejected_count += 1
            self.current_idx += 1
            self._show_current_proposal()

    def _previous(self):
        """Go back to the previous proposal."""
        if self.current_idx > 0:
            prev_proposal = self.proposals[self.current_idx - 1]
            if prev_proposal.approved is True:
                self.approved_count -= 1
            elif prev_proposal.approved is False:
                self.rejected_count -= 1
            prev_proposal.approved = None

            self.current_idx -= 1
            self._show_current_proposal()

    def _next(self):
        """Skip to the next proposal without deciding."""
        if self.current_idx < len(self.proposals):
            self.current_idx += 1
            self._show_current_proposal()

    def _finish(self):
        """All proposals reviewed."""
        message = (f"Review Complete!\n\n"
                   f"Approved: {self.approved_count}\n"
                   f"Rejected: {self.rejected_count}\n"
                   f"Pending: {len(self.proposals) - self.approved_count - self.rejected_count}")
        messagebox.showinfo("Review Complete", message)
        self.root.quit()

    def run(self):
        """Start the GUI event loop."""
        self.root.mainloop()
        self.root.destroy()
        return self.proposals


class SSLReclassificationFramework:
    """
    Semi-supervised reclassification using neural networks + label propagation.
    """

    def __init__(self, nn_confidence_threshold=0.90, lp_confidence_threshold=0.90,
                 require_agreement=True, labeled_fraction=0.1, batch_size=256, device='cuda'):
        """
        Args:
            nn_confidence_threshold: Min confidence for neural network
            lp_confidence_threshold: Min confidence for label propagation
            require_agreement: Only propose when both methods agree
            labeled_fraction: Fraction of data to treat as labeled for SSL
        """
        self.nn_threshold = nn_confidence_threshold
        self.lp_threshold = lp_confidence_threshold
        self.require_agreement = require_agreement
        self.labeled_fraction = labeled_fraction
        self.batch_size = batch_size
        self.device = device if torch.cuda.is_available() else 'cpu'

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, "..", "data", "processed")
        self.output_dir = os.path.join(self.base_dir, "..", "data", "new_set")

        print(f"Using device: {self.device}")
        print(f"NN confidence threshold: {self.nn_threshold}")
        print(f"LP confidence threshold: {self.lp_threshold}")
        print(f"Require agreement: {self.require_agreement}")
        print(f"Original data: {self.data_dir}")
        print(f"New dataset will be written to: {self.output_dir}")

    def load_data(self):
        """Load FashionMNIST data from CSV files."""
        print("\n[1/6] Loading FashionMNIST data...")

        train_path = os.path.join(self.data_dir, "mnist_train.csv")
        test_path = os.path.join(self.data_dir, "mnist_test.csv")

        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Train data not found at {train_path}. "
                                    f"Run extract_mnist.py first.")

        # Load training data
        train_data = []
        with open(train_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            train_data = list(reader)

        # Load test data
        test_data = []
        with open(test_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            test_data = list(reader)

        # Parse train
        self.train_labels = np.array([int(row[0]) for row in train_data])
        self.train_images = np.array([[int(px) for px in row[1:]]
                                      for row in train_data], dtype=np.float32) / 255.0

        # Parse test
        self.test_labels = np.array([int(row[0]) for row in test_data])
        self.test_images = np.array([[int(px) for px in row[1:]]
                                     for row in test_data], dtype=np.float32) / 255.0

        print(f"  Loaded {len(self.train_images)} training samples")
        print(f"  Loaded {len(self.test_images)} test samples")

        return self

    def split_labeled_unlabeled(self):
        """Split training data into labeled and unlabeled subsets for SSL."""
        print(f"\n[2/6] Creating SSL split ({self.labeled_fraction:.0%} labeled)...")

        set_seed(42)
        n_total = len(self.train_images)
        n_labeled = int(n_total * self.labeled_fraction)

        # Random split
        indices = np.random.permutation(n_total)
        labeled_idx = indices[:n_labeled]
        unlabeled_idx = indices[n_labeled:]

        self.labeled_images = self.train_images[labeled_idx]
        self.labeled_labels = self.train_labels[labeled_idx]
        self.unlabeled_images = self.train_images[unlabeled_idx]
        self.unlabeled_labels = self.train_labels[unlabeled_idx]  # Ground truth (hidden for SSL)
        self.unlabeled_idx = unlabeled_idx  # Store indices for tracking

        print(f"  Labeled set: {len(self.labeled_images)} samples")
        print(f"  Unlabeled set: {len(self.unlabeled_images)} samples")

        return self

    def train_network(self, epochs=30, hidden_size=512, lr=0.001):
        """Train neural network on LABELED subset only."""
        print(f"\n[3/6] Training neural network on labeled data ({epochs} epochs)...")

        set_seed(42)

        # Create data loader for labeled data only
        labeled_dataset = TensorDataset(
            torch.FloatTensor(self.labeled_images),
            torch.LongTensor(self.labeled_labels)
        )
        labeled_loader = DataLoader(labeled_dataset, batch_size=self.batch_size, shuffle=True)

        # Initialize model
        self.model = NeuralNet(
            input_size=784,
            hidden_size=hidden_size,
            output_size=10,
            init_strategy="he",
            lr=lr,
            momentum=0.9,
            lambda1=1e-5
        ).to(self.device)

        # Training loop
        for epoch in range(epochs):
            train_loss, train_acc = self.model.train_epoch(labeled_loader, self.device)

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}/{epochs} | "
                      f"Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")

        print(f"  Final accuracy on labeled set: {train_acc:.4f}")

        return self

    def run_label_propagation(self):
        """Run label propagation on unlabeled data."""
        print(f"\n[4/6] Running label propagation...")

        self.label_propagator = LabelPropagation(
            sigma=10.0,
            max_iter=50,
            k_neighbors=10,
            num_classes=10
        )

        # Run propagation
        self.lp_predictions = self.label_propagator.propagate(
            X_labeled=self.labeled_images,
            y_labeled=self.labeled_labels,
            X_unlabeled=self.unlabeled_images
        )

        print(f"  Generated {len(self.lp_predictions)} soft pseudo-labels")

        return self

    def identify_proposals(self):
        """
        Analyze all unlabeled samples and categorize them:
          - Confident+correct → Auto-include in new dataset
          - Confident+disagree → Propose for review
          - Low confidence → Exclude from new dataset
        """
        print(f"\n[5/6] Analyzing SSL predictions...")

        proposals = []
        self.confident_correct_indices = []  # Unlabeled samples that are confident+correct

        # Get neural network predictions on unlabeled data
        unlabeled_dataset = TensorDataset(
            torch.FloatTensor(self.unlabeled_images),
            torch.LongTensor(self.unlabeled_labels)
        )
        unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=self.batch_size,
                                      shuffle=False)

        self.model.eval()
        nn_predictions = []
        nn_confidences = []

        with torch.no_grad():
            for batch_X, _ in unlabeled_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                probs = torch.softmax(outputs, dim=1)

                max_probs, predictions = torch.max(probs, dim=1)
                nn_predictions.extend(predictions.cpu().numpy())
                nn_confidences.extend(max_probs.cpu().numpy())

        nn_predictions = np.array(nn_predictions)
        nn_confidences = np.array(nn_confidences)

        # Get label propagation predictions
        lp_predictions = self.lp_predictions.argmax(axis=1)
        lp_confidences = self.lp_predictions.max(axis=1)

        # Analyze each sample
        for i in range(len(self.unlabeled_images)):
            current_label = self.unlabeled_labels[i]
            nn_pred = nn_predictions[i]
            nn_conf = nn_confidences[i]
            lp_pred = lp_predictions[i]
            lp_conf = lp_confidences[i]

            # Check confidence levels
            nn_confident = nn_conf >= self.nn_threshold
            lp_confident = lp_conf >= self.lp_threshold
            both_confident = nn_confident and lp_confident

            # Check agreement
            both_agree = (nn_pred == lp_pred)
            agrees_with_current = (nn_pred == current_label and lp_pred == current_label)

            # Categorize sample
            if self.require_agreement:
                # Need both methods to be confident and agree
                if both_confident and both_agree:
                    if agrees_with_current:
                        # Confident+correct → keep as-is
                        self.confident_correct_indices.append(i)
                    else:
                        # Confident but disagrees → needs review
                        original_idx = self.unlabeled_idx[i]
                        proposal = SSLProposal(
                            index=int(original_idx),
                            image=self.unlabeled_images[i],
                            old_label=int(current_label),
                            nn_label=int(nn_pred),
                            nn_confidence=float(nn_conf),
                            lp_label=int(lp_pred),
                            lp_confidence=float(lp_conf),
                            dataset_type='train'
                        )
                        proposals.append(proposal)
                # else: low confidence or disagreement → exclude
            else:
                # At least one method confident
                if nn_confident or lp_confident:
                    if agrees_with_current and both_confident:
                        # Both correct → keep
                        self.confident_correct_indices.append(i)
                    elif (nn_confident and nn_pred != current_label) or \
                         (lp_confident and lp_pred != current_label):
                        # At least one disagrees → review
                        original_idx = self.unlabeled_idx[i]
                        proposal = SSLProposal(
                            index=int(original_idx),
                            image=self.unlabeled_images[i],
                            old_label=int(current_label),
                            nn_label=int(nn_pred),
                            nn_confidence=float(nn_conf),
                            lp_label=int(lp_pred),
                            lp_confidence=float(lp_conf),
                            dataset_type='train'
                        )
                        proposals.append(proposal)

        self.proposals = proposals

        # Statistics
        agreement_count = sum(1 for p in proposals if p.agreement)
        excluded = len(self.unlabeled_images) - len(self.confident_correct_indices) - len(proposals)

        print(f"  Unlabeled samples analyzed: {len(self.unlabeled_images)}")
        print(f"    - {len(self.confident_correct_indices)} confident+correct (auto-include)")
        print(f"    - {len(proposals)} need review ({agreement_count} with agreement, "
              f"{len(proposals) - agreement_count} with disagreement)")
        print(f"    - {excluded} low confidence (excluded)")

        return self

    def review_proposals(self):
        """Launch GUI for manual review of proposals."""
        if not self.proposals:
            print("\n[6/6] No proposals to review!")
            return self

        print(f"\n[6/6] Launching GUI for manual review...")
        print(f"  Use 'A' to approve, 'R' to reject")
        print(f"  Arrow keys to navigate")

        gui = SSLReviewGUI(self.proposals)
        self.proposals = gui.run()

        approved = sum(1 for p in self.proposals if p.approved is True)
        print(f"\n  Review complete: {approved} proposals approved")

        return self

    def apply_changes(self):
        """
        Create new dataset in data/new_set containing:
          - All labeled samples (from SSL split - always high quality)
          - Confident+correct unlabeled samples (unchanged)
          - Approved reclassifications (with new labels)

        Original dataset in data/processed remains untouched.
        """
        print(f"\n[7/7] Creating new dataset...")

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        approved_proposals = [p for p in self.proposals if p.approved is True]

        # Calculate new dataset size
        n_labeled = len(self.labeled_images)
        n_confident_correct = len(self.confident_correct_indices)
        n_approved = len(approved_proposals)
        new_size = n_labeled + n_confident_correct + n_approved

        print(f"\n  Creating new training set ({new_size} samples):")
        print(f"    - {n_labeled} labeled samples (SSL split - kept as-is)")
        print(f"    - {n_confident_correct} unlabeled confident+correct (kept as-is)")
        print(f"    - {n_approved} approved reclassifications")

        self._create_new_dataset(
            original_file=os.path.join(self.data_dir, "mnist_train.csv"),
            output_file=os.path.join(self.output_dir, "mnist_train.csv"),
            approved_proposals=approved_proposals
        )

        print(f"\n✓ New dataset created in: {self.output_dir}")
        print(f"  Original dataset preserved in: {self.data_dir}")

        return self

    def _create_new_dataset(self, original_file, output_file, approved_proposals):
        """
        Create a new dataset file containing only high-quality SSL samples.

        Args:
            original_file: Path to original CSV
            output_file: Path to new CSV to create
            approved_proposals: Proposals with corrected labels
        """
        # Read original file
        with open(original_file, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        # Create new dataset
        new_rows = [header]

        # Add all labeled samples (from SSL split) - always included
        labeled_indices = sorted(set(range(len(self.train_images))) - set(self.unlabeled_idx))
        for idx in labeled_indices:
            new_rows.append(rows[idx])

        # Add confident+correct unlabeled samples (unchanged)
        for i in self.confident_correct_indices:
            original_idx = self.unlabeled_idx[i]
            new_rows.append(rows[original_idx])

        # Add approved reclassifications (with new labels)
        for proposal in approved_proposals:
            row = rows[proposal.index].copy()
            # Use consensus label if both methods agree, otherwise use NN prediction
            new_label = proposal.new_label if proposal.new_label is not None else proposal.nn_label
            row[0] = str(new_label)
            new_rows.append(row)

        # Write new dataset
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(new_rows)

        print(f"    Wrote {len(new_rows) - 1} samples to {os.path.basename(output_file)}")


def main():
    """Run the complete SSL reclassification pipeline."""
    print("="*70)
    print("FashionMNIST Semi-Supervised Reclassification Framework")
    print("Neural Network + Label Propagation")
    print("="*70)

    framework = SSLReclassificationFramework(
        nn_confidence_threshold=0.90,  # Neural network confidence
        lp_confidence_threshold=0.90,  # Label propagation confidence
        require_agreement=True,        # Only propose when both methods agree
        labeled_fraction=0.1,          # Use 10% as labeled, 90% as unlabeled
        batch_size=256,
        device='cuda'
    )

    (framework
     .load_data()
     .split_labeled_unlabeled()
     .train_network(epochs=30, hidden_size=512, lr=0.001)
     .run_label_propagation()
     .identify_proposals()
     .review_proposals()
     .apply_changes())

    print("\nDone!")


if __name__ == "__main__":
    main()
