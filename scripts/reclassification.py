"""
Semi-Supervised Reclassification Framework

This framework trains a neural network on FashionMNIST, identifies high-confidence
predictions that differ from current labels, and presents them in a GUI for manual
review and approval. Approved changes are written back to the dataset.

FashionMNIST Labels:
    0: T-shirt/top
    1: Trouser
    2: Pullover
    3: Dress
    4: Coat
    5: Sandal
    6: Shirt
    7: Sneaker
    8: Bag
    9: Ankle boot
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

# FashionMNIST class names
CLASS_NAMES = {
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


class ReclassificationProposal:
    """Stores a single reclassification proposal."""
    def __init__(self, index, image, old_label, new_label, confidence, dataset_type):
        self.index = index  # Index in the dataset
        self.image = image  # 28x28 numpy array
        self.old_label = old_label
        self.new_label = new_label
        self.confidence = confidence
        self.dataset_type = dataset_type  # 'train' or 'test'
        self.approved = None  # None = pending, True = approved, False = rejected


class ReclassificationGUI:
    """Interactive GUI for reviewing and approving reclassification proposals."""

    def __init__(self, proposals):
        self.proposals = proposals
        self.current_idx = 0
        self.approved_count = 0
        self.rejected_count = 0

        self.root = tk.Tk()
        self.root.title("FashionMNIST Reclassification Review")
        self.root.geometry("600x700")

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

        # Information panel
        info_frame = ttk.LabelFrame(self.root, text="Reclassification Details", padding="10")
        info_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.old_label_text = ttk.Label(info_frame, text="", font=("Arial", 12, "bold"))
        self.old_label_text.pack(pady=5)

        ttk.Label(info_frame, text="⬇", font=("Arial", 20)).pack()

        self.new_label_text = ttk.Label(info_frame, text="", font=("Arial", 12, "bold"),
                                        foreground="green")
        self.new_label_text.pack(pady=5)

        self.confidence_text = ttk.Label(info_frame, text="", font=("Arial", 10))
        self.confidence_text.pack(pady=5)

        self.dataset_text = ttk.Label(info_frame, text="", font=("Arial", 9),
                                      foreground="gray")
        self.dataset_text.pack(pady=2)

        # Decision buttons
        button_frame = ttk.Frame(self.root, padding="10")
        button_frame.pack(fill=tk.X)

        ttk.Button(button_frame, text="✓ Approve (A)",
                   command=self._approve, style="Approve.TButton").pack(side=tk.LEFT,
                                                                         expand=True,
                                                                         fill=tk.X,
                                                                         padx=5)
        ttk.Button(button_frame, text="✗ Reject (R)",
                   command=self._reject, style="Reject.TButton").pack(side=tk.LEFT,
                                                                       expand=True,
                                                                       fill=tk.X,
                                                                       padx=5)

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

        proposal = self.proposals[self.current_idx]

        # Update progress
        progress_text = f"Proposal {self.current_idx + 1} of {len(self.proposals)}"
        self.progress_label.config(text=progress_text)
        self.progress_bar['maximum'] = len(self.proposals)
        self.progress_bar['value'] = self.current_idx + 1

        # Display image (scale up for visibility)
        img_array = proposal.image.reshape(28, 28)
        img_array = (img_array * 255).astype(np.uint8)
        img = Image.fromarray(img_array, mode='L')
        img = img.resize((280, 280), Image.NEAREST)  # 10x scale
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo)
        self.image_label.image = photo  # Keep a reference

        # Update labels
        old_text = f"Current Label: {proposal.old_label} - {CLASS_NAMES[proposal.old_label]}"
        new_text = f"Proposed Label: {proposal.new_label} - {CLASS_NAMES[proposal.new_label]}"
        conf_text = f"Model Confidence: {proposal.confidence:.2%}"
        dataset_text = f"Dataset: {proposal.dataset_type.upper()} | Index: {proposal.index}"

        self.old_label_text.config(text=old_text)
        self.new_label_text.config(text=new_text)
        self.confidence_text.config(text=conf_text)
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
            # Undo the previous decision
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


class ReclassificationFramework:
    """Main framework for semi-supervised reclassification."""

    def __init__(self, confidence_threshold=0.95, batch_size=256, device='cuda'):
        self.confidence_threshold = confidence_threshold
        self.batch_size = batch_size
        self.device = device if torch.cuda.is_available() else 'cpu'

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, "..", "data", "processed")
        self.output_dir = os.path.join(self.base_dir, "..", "data", "new_set")

        print(f"Using device: {self.device}")
        print(f"Confidence threshold: {self.confidence_threshold}")
        print(f"Original data: {self.data_dir}")
        print(f"New dataset will be written to: {self.output_dir}")

    def load_data(self):
        """Load FashionMNIST data from CSV files."""
        print("\n[1/5] Loading FashionMNIST data...")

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

    def train_network(self, epochs=50, hidden_size=512, lr=0.001):
        """Train a neural network on the current dataset."""
        print(f"\n[2/5] Training neural network ({epochs} epochs)...")

        set_seed(42)

        # Create data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(self.train_images),
            torch.LongTensor(self.train_labels)
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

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
            train_loss, train_acc = self.model.train_epoch(train_loader, self.device)

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}/{epochs} | "
                      f"Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")

        print(f"  Final training accuracy: {train_acc:.4f}")

        return self

    def identify_proposals(self, check_train=True, check_test=False):
        """
        Identify high-confidence predictions and categorize them:
          - Correct + confident → Auto-include in new dataset
          - Incorrect + confident → Propose for review
          - Low confidence → Exclude from new dataset

        Args:
            check_train: Whether to check training set
            check_test: Whether to check test set
        """
        print(f"\n[3/5] Analyzing predictions and identifying proposals...")
        print(f"  High confidence threshold: {self.confidence_threshold}")

        proposals = []
        self.train_confident_correct = []  # Indices of correct+confident samples
        self.test_confident_correct = []

        if check_train:
            train_proposals, train_correct = self._find_proposals(
                self.train_images,
                self.train_labels,
                'train'
            )
            proposals.extend(train_proposals)
            self.train_confident_correct = train_correct
            print(f"  Training: {len(train_correct)} confident+correct, "
                  f"{len(train_proposals)} need review, "
                  f"{len(self.train_images) - len(train_correct) - len(train_proposals)} low confidence (excluded)")

        if check_test:
            test_proposals, test_correct = self._find_proposals(
                self.test_images,
                self.test_labels,
                'test'
            )
            proposals.extend(test_proposals)
            self.test_confident_correct = test_correct
            print(f"  Test: {len(test_correct)} confident+correct, "
                  f"{len(test_proposals)} need review, "
                  f"{len(self.test_images) - len(test_correct) - len(test_proposals)} low confidence (excluded)")

        self.proposals = proposals
        print(f"  Total proposals for review: {len(proposals)}")

        return self

    def _find_proposals(self, images, labels, dataset_type):
        """
        Analyze predictions and categorize samples.

        Returns:
            proposals: List of samples needing review
            confident_correct_indices: Indices of confident+correct samples
        """
        proposals = []
        confident_correct_indices = []

        dataset = TensorDataset(
            torch.FloatTensor(images),
            torch.LongTensor(labels)
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        self.model.eval()
        idx = 0

        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X)
                probs = torch.softmax(outputs, dim=1)

                max_probs, predictions = torch.max(probs, dim=1)

                for i in range(len(batch_X)):
                    confidence = max_probs[i].item()
                    predicted = predictions[i].item()
                    actual = batch_y[i].item()

                    if confidence >= self.confidence_threshold:
                        if predicted == actual:
                            # Confident and correct - auto-include in new dataset
                            confident_correct_indices.append(idx)
                        else:
                            # Confident but disagrees - needs human review
                            proposal = ReclassificationProposal(
                                index=idx,
                                image=images[idx],
                                old_label=actual,
                                new_label=predicted,
                                confidence=confidence,
                                dataset_type=dataset_type
                            )
                            proposals.append(proposal)
                    # else: low confidence - will be excluded from new dataset

                    idx += 1

        return proposals, confident_correct_indices

    def review_proposals(self):
        """Launch GUI for manual review of proposals."""
        if not self.proposals:
            print("\n[4/5] No proposals to review!")
            return self

        print(f"\n[4/5] Launching GUI for manual review...")
        print(f"  Use 'A' to approve, 'R' to reject")
        print(f"  Arrow keys to navigate")

        gui = ReclassificationGUI(self.proposals)
        self.proposals = gui.run()

        approved = sum(1 for p in self.proposals if p.approved is True)
        print(f"\n  Review complete: {approved} proposals approved")

        return self

    def apply_changes(self):
        """
        Create new dataset in data/new_set containing:
          - All confident+correct samples (unchanged)
          - Approved reclassifications (with new labels)

        Original dataset in data/processed remains untouched.
        """
        print(f"\n[5/5] Creating new dataset...")

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Group approved proposals by dataset
        approved_proposals = [p for p in self.proposals if p.approved is True]
        train_approved = [p for p in approved_proposals if p.dataset_type == 'train']
        test_approved = [p for p in approved_proposals if p.dataset_type == 'test']

        # Create new training set
        if hasattr(self, 'train_confident_correct') or train_approved:
            new_train_size = len(self.train_confident_correct) + len(train_approved)
            print(f"\n  Creating new training set ({new_train_size} samples):")
            print(f"    - {len(self.train_confident_correct)} confident+correct (kept as-is)")
            print(f"    - {len(train_approved)} approved reclassifications")

            self._create_new_dataset(
                original_file=os.path.join(self.data_dir, "mnist_train.csv"),
                output_file=os.path.join(self.output_dir, "mnist_train.csv"),
                confident_correct_indices=self.train_confident_correct,
                approved_proposals=train_approved
            )

        # Create new test set
        if hasattr(self, 'test_confident_correct') or test_approved:
            new_test_size = len(self.test_confident_correct) + len(test_approved)
            print(f"\n  Creating new test set ({new_test_size} samples):")
            print(f"    - {len(self.test_confident_correct)} confident+correct (kept as-is)")
            print(f"    - {len(test_approved)} approved reclassifications")

            self._create_new_dataset(
                original_file=os.path.join(self.data_dir, "mnist_test.csv"),
                output_file=os.path.join(self.output_dir, "mnist_test.csv"),
                confident_correct_indices=self.test_confident_correct,
                approved_proposals=test_approved
            )

        print(f"\n✓ New dataset created in: {self.output_dir}")
        print(f"  Original dataset preserved in: {self.data_dir}")

        return self

    def _create_new_dataset(self, original_file, output_file, confident_correct_indices,
                            approved_proposals):
        """
        Create a new dataset file containing only high-quality samples.

        Args:
            original_file: Path to original CSV
            output_file: Path to new CSV to create
            confident_correct_indices: Indices of samples to keep as-is
            approved_proposals: Proposals with corrected labels
        """
        # Read original file
        with open(original_file, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        # Create new dataset
        new_rows = [header]

        # Add confident+correct samples (unchanged)
        for idx in confident_correct_indices:
            new_rows.append(rows[idx])

        # Add approved reclassifications (with new labels)
        for proposal in approved_proposals:
            row = rows[proposal.index].copy()
            row[0] = str(proposal.new_label)  # Update label
            new_rows.append(row)

        # Write new dataset
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(new_rows)

        print(f"    Wrote {len(new_rows) - 1} samples to {os.path.basename(output_file)}")


def main():
    """Run the complete reclassification pipeline."""
    print("="*60)
    print("FashionMNIST Semi-Supervised Reclassification Framework")
    print("="*60)

    framework = ReclassificationFramework(
        confidence_threshold=0.98,  # Very high confidence threshold
        batch_size=256,
        device='cuda'
    )

    (framework
     .load_data()
     .train_network(epochs=30, hidden_size=512, lr=0.001)
     .identify_proposals(check_train=True, check_test=False)
     .review_proposals()
     .apply_changes())

    print("\nDone!")


if __name__ == "__main__":
    main()
