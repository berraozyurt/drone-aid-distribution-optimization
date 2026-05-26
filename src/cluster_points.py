from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans


# Project settings
RANDOM_SEED = 42
NUMBER_OF_CLUSTERS = 4
MIN_CLUSTERS = 1
MAX_CLUSTERS = 10

# File paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def create_elbow_curve(aid_points: pd.DataFrame) -> None:
    """Create an elbow curve to examine possible cluster counts."""
    possible_cluster_counts = list(
        range(MIN_CLUSTERS, min(MAX_CLUSTERS, len(aid_points)) + 1)
    )
    inertia_values = []

    features = aid_points[["x", "y"]]

    for cluster_count in possible_cluster_counts:
        model = KMeans(
            n_clusters=cluster_count,
            random_state=RANDOM_SEED,
            n_init=10,
        )
        model.fit(features)
        inertia_values.append(model.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(possible_cluster_counts, inertia_values, marker="o")
    plt.title("Elbow Curve for K-Means Clustering")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.xticks(possible_cluster_counts)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "elbow_curve.png", dpi=300)
    plt.close()


def create_cluster_map(
    coordinates: pd.DataFrame,
    clustered_points: pd.DataFrame,
    model: KMeans,
) -> None:
    """Visualize the aid points, depot and cluster centroids."""
    plt.figure(figsize=(10, 7))

    for cluster_number in sorted(clustered_points["cluster"].unique()):
        cluster_data = clustered_points[
            clustered_points["cluster"] == cluster_number
        ]

        plt.scatter(
            cluster_data["x"],
            cluster_data["y"],
            label=f"Cluster {cluster_number}",
            s=60,
        )

    depot = coordinates[coordinates["point"] == "Depot"]

    plt.scatter(
        depot["x"],
        depot["y"],
        marker="*",
        s=260,
        label="Depot",
    )

    plt.scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        marker="X",
        s=180,
        label="Cluster Centroids",
    )

    plt.title("Geographical Clustering of Aid Demand Points")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "cluster_map.png", dpi=300)
    plt.close()


def cluster_points() -> None:
    """Cluster aid demand points based on geographical coordinates."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    coordinates = pd.read_csv(DATA_DIR / "point_coordinates.csv")

    aid_points = coordinates[coordinates["point"] != "Depot"].copy()

    features = aid_points[["x", "y"]]

    create_elbow_curve(aid_points)

    model = KMeans(
        n_clusters=NUMBER_OF_CLUSTERS,
        random_state=RANDOM_SEED,
        n_init=10,
    )

    aid_points["cluster"] = model.fit_predict(features) + 1

    cluster_assignments = aid_points[
        ["point", "x", "y", "cluster"]
    ].sort_values(by=["cluster", "point"])

    cluster_assignments.to_csv(
        DATA_DIR / "cluster_assignments.csv",
        index=False,
    )

    create_cluster_map(coordinates, cluster_assignments, model)

    print("Clustering completed successfully.")
    print(f"Number of clusters: {NUMBER_OF_CLUSTERS}")
    print("Cluster distribution:")

    cluster_distribution = (
        cluster_assignments["cluster"]
        .value_counts()
        .sort_index()
    )

    for cluster_number, point_count in cluster_distribution.items():
        print(f"  Cluster {cluster_number}: {point_count} points")

    print(f"Cluster assignments saved in: {DATA_DIR}")
    print(f"Visual results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    cluster_points()