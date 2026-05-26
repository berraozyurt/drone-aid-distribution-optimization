from pathlib import Path

import numpy as np
import pandas as pd


# Project settings
RANDOM_SEED = 42
NUMBER_OF_AID_POINTS = 41
DEPOT_COORDINATES = (0, 73)
COORDINATE_MIN = 0
COORDINATE_MAX = 100

# File paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def generate_unique_points(
    rng: np.random.Generator,
    number_of_points: int,
    excluded_point: tuple[int, int],
) -> list[tuple[int, int]]:
    """Generate unique aid point coordinates excluding the depot location."""
    points = set()

    while len(points) < number_of_points:
        x = int(rng.integers(COORDINATE_MIN, COORDINATE_MAX))
        y = int(rng.integers(COORDINATE_MIN, COORDINATE_MAX))
        point = (x, y)

        if point != excluded_point:
            points.add(point)

    return sorted(points)


def calculate_distance_matrix(coordinates: pd.DataFrame) -> pd.DataFrame:
    """Calculate Euclidean distances between all locations."""
    location_names = coordinates["point"].tolist()
    coordinate_values = coordinates[["x", "y"]].to_numpy()

    differences = coordinate_values[:, np.newaxis, :] - coordinate_values[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences**2, axis=2))

    return pd.DataFrame(distances, index=location_names, columns=location_names)


def generate_data() -> None:
    """Generate reproducible coordinates, aid demands and distance matrix."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    aid_points = generate_unique_points(
        rng=rng,
        number_of_points=NUMBER_OF_AID_POINTS,
        excluded_point=DEPOT_COORDINATES,
    )

    location_names = ["Depot"] + [
        f"Point-{index}" for index in range(1, NUMBER_OF_AID_POINTS + 1)
    ]

    all_coordinates = [DEPOT_COORDINATES] + aid_points

    coordinates = pd.DataFrame(
        {
            "point": location_names,
            "x": [coordinate[0] for coordinate in all_coordinates],
            "y": [coordinate[1] for coordinate in all_coordinates],
        }
    )

    aid_demands = pd.DataFrame(
        {
            "point": location_names[1:],
            "medical_supplies": rng.integers(1, 11, size=NUMBER_OF_AID_POINTS),
            "food_supplies": rng.integers(1, 11, size=NUMBER_OF_AID_POINTS),
        }
    )

    distance_matrix = calculate_distance_matrix(coordinates)

    coordinates.to_csv(DATA_DIR / "point_coordinates.csv", index=False)
    aid_demands.to_csv(DATA_DIR / "aid_demands.csv", index=False)
    distance_matrix.to_csv(DATA_DIR / "distance_matrix.csv", index_label="point")

    print("Data generation completed successfully.")
    print(f"Generated {NUMBER_OF_AID_POINTS} aid demand points.")
    print(f"Files saved in: {DATA_DIR}")


if __name__ == "__main__":
    generate_data()