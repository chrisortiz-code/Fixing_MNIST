import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler
import os
import time

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data', 'processed')

TRAIN_PATH = os.path.join(DATA_DIR, 'mnist_train.csv')
TEST_PATH = os.path.join(DATA_DIR, 'mnist_test.csv')

SAMPLE_SIZE = 5000  # t-SNE is slow, keeping sample size manageable

# Fashion MNIST Mapping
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


def load_data():
    print(f"Looking for data in: {DATA_DIR}")

    if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Files not found. Checked: {TRAIN_PATH}")

    df_train = pd.read_csv(TRAIN_PATH)
    df_test = pd.read_csv(TEST_PATH)

    # Metadata for hovering
    df_train['source_file'] = 'mnist_train.csv'
    df_train['original_row_id'] = df_train.index

    df_test['source_file'] = 'mnist_test.csv'
    df_test['original_row_id'] = df_test.index

    # Combine
    df = pd.concat([df_train, df_test], ignore_index=True)

    # 1. APPLY LABEL NAMES HERE
    # We map the numeric 'label' column to the human string
    df['label_name'] = df['label'].map(LABEL_NAMES)

    # Sample for performance
    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        print(f"Dataset has {len(df)} rows. Sampling {SAMPLE_SIZE} for t-SNE...")
        df = df.sample(n=SAMPLE_SIZE, random_state=42).copy()

    return df


def run():
    start_time = time.time()

    # 1. Load Data
    df = load_data()

    # 2. Preprocess
    # Drop non-pixel columns (including our new label_name)
    feature_cols = [c for c in df.columns if c not in ['label', 'label_name', 'source_file', 'original_row_id']]
    X = df[feature_cols].values

    print("Normalizing pixel data...")
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. K-Means
    print("Running K-Means (k=10)...")
    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df['cluster_id'] = clusters.astype(str)

    # 4. t-SNE
    print("Running t-SNE (calculating 2D projection)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, init='pca', learning_rate='auto')
    projections = tsne.fit_transform(X_scaled)

    df['tsne_x'] = projections[:, 0]
    df['tsne_y'] = projections[:, 1]

    print(f"Done in {round(time.time() - start_time, 2)} seconds.")

    # 5. Interactive Plot
    print("Generating interactive plot...")

    fig = px.scatter(
        df,
        x='tsne_x',
        y='tsne_y',
        color='cluster_id',
        title=f'Fashion MNIST t-SNE Projection (Sample: {SAMPLE_SIZE})',
        labels={'cluster_id': 'K-Means Cluster'},
        hover_data={
            'tsne_x': False,
            'tsne_y': False,
            'source_file': True,
            'original_row_id': True,
            'label': True,  # Shows "4"
            'label_name': True,  # Shows "Coat"
            'cluster_id': True
        },
        opacity=0.8
    )

    fig.update_traces(marker=dict(size=5))
    fig.update_layout(
        plot_bgcolor='white',
        xaxis_title="t-SNE Dimension 1",
        yaxis_title="t-SNE Dimension 2",
        hovermode='closest'
    )

    print("Opening in browser...")
    fig.show()


if __name__ == "__main__":
    run()