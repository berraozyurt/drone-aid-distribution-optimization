from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DRONE_CAPACITY = 30
DEPOT_NAME = "Depot"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_project_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load coordinates, demands, cluster assignments and distances."""
    coordinates = pd.read_csv(
        DATA_DIR / "point_coordinates.csv"
    ).set_index("point")

    aid_demands = pd.read_csv(
        DATA_DIR / "aid_demands.csv"
    ).set_index("point")

    cluster_assignments = pd.read_csv(
        DATA_DIR / "cluster_assignments.csv"
    ).set_index("point")

    distance_matrix = pd.read_csv(
        DATA_DIR / "distance_matrix.csv",
        index_col="point",
    )

    remaining_demands = cluster_assignments[["cluster"]].join(aid_demands)

    remaining_demands["remaining_medical"] = (
        remaining_demands["medical_supplies"]
    )
    remaining_demands["remaining_food"] = (
        remaining_demands["food_supplies"]
    )

    return coordinates, cluster_assignments, remaining_demands, distance_matrix


def choose_next_point(
    current_point: str,
    candidate_points: list[str],
    distance_matrix: pd.DataFrame,
) -> str:
    """Choose the nearest aid point that still has unmet demand."""
    return min(
        candidate_points,
        key=lambda point: distance_matrix.loc[current_point, point],
    )


def deliver_supplies(
    point: str,
    remaining_capacity: int,
    cluster_demands: pd.DataFrame,
) -> tuple[int, int, int]:
    """Deliver supplies without exceeding demand or drone capacity."""
    medical_need = int(cluster_demands.at[point, "remaining_medical"])
    medical_delivered = min(medical_need, remaining_capacity)
    remaining_capacity -= medical_delivered

    food_need = int(cluster_demands.at[point, "remaining_food"])
    food_delivered = min(food_need, remaining_capacity)
    remaining_capacity -= food_delivered

    cluster_demands.at[point, "remaining_medical"] -= medical_delivered
    cluster_demands.at[point, "remaining_food"] -= food_delivered

    return remaining_capacity, medical_delivered, food_delivered


def plan_cluster_routes(
    cluster_number: int,
    cluster_demands: pd.DataFrame,
    distance_matrix: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict], list[dict], list[list[str]]]:
    """Plan repeated depot-to-depot trips for one drone and one cluster."""
    delivery_log = []
    route_summary = []
    trip_routes = []
    trip_number = 0

    while (
        cluster_demands[["remaining_medical", "remaining_food"]]
        .to_numpy()
        .sum()
        > 0
    ):
        trip_number += 1

        current_point = DEPOT_NAME
        remaining_capacity = DRONE_CAPACITY
        route = [DEPOT_NAME]
        total_distance = 0.0
        total_medical_delivered = 0
        total_food_delivered = 0
        stop_number = 0

        while remaining_capacity > 0:
            pending_points = cluster_demands.index[
                (
                    cluster_demands["remaining_medical"]
                    + cluster_demands["remaining_food"]
                )
                > 0
            ].tolist()

            if not pending_points:
                break

            next_point = choose_next_point(
                current_point,
                pending_points,
                distance_matrix,
            )

            travelled_distance = float(
                distance_matrix.loc[current_point, next_point]
            )
            total_distance += travelled_distance
            stop_number += 1

            (
                remaining_capacity,
                medical_delivered,
                food_delivered,
            ) = deliver_supplies(
                next_point,
                remaining_capacity,
                cluster_demands,
            )

            delivery_log.append(
                {
                    "drone": f"Drone-{cluster_number}",
                    "cluster": cluster_number,
                    "trip": trip_number,
                    "stop": stop_number,
                    "from_point": current_point,
                    "delivery_point": next_point,
                    "travelled_distance": round(travelled_distance, 2),
                    "medical_delivered": medical_delivered,
                    "food_delivered": food_delivered,
                    "total_delivered": medical_delivered + food_delivered,
                    "remaining_capacity": remaining_capacity,
                    "point_remaining_medical": int(
                        cluster_demands.at[next_point, "remaining_medical"]
                    ),
                    "point_remaining_food": int(
                        cluster_demands.at[next_point, "remaining_food"]
                    ),
                }
            )

            total_medical_delivered += medical_delivered
            total_food_delivered += food_delivered

            route.append(next_point)
            current_point = next_point

        return_distance = float(distance_matrix.loc[current_point, DEPOT_NAME])
        total_distance += return_distance
        route.append(DEPOT_NAME)

        route_summary.append(
            {
                "drone": f"Drone-{cluster_number}",
                "cluster": cluster_number,
                "trip": trip_number,
                "route": " -> ".join(route),
                "total_distance": round(total_distance, 2),
                "medical_delivered": total_medical_delivered,
                "food_delivered": total_food_delivered,
                "total_delivered": (
                    total_medical_delivered + total_food_delivered
                ),
            }
        )

        trip_routes.append(route)

    return cluster_demands, delivery_log, route_summary, trip_routes


def create_delivery_routes_plot(
    coordinates: pd.DataFrame,
    cluster_assignments: pd.DataFrame,
    routes_by_cluster: dict[int, list[list[str]]],
) -> None:
    """Visualize aid points and planned delivery trips with consistent colors."""
    plt.figure(figsize=(12, 8))

    color_map = plt.get_cmap("tab10")

    for cluster_number in sorted(cluster_assignments["cluster"].unique()):
        color = color_map(cluster_number - 1)

        points = cluster_assignments[
            cluster_assignments["cluster"] == cluster_number
        ]

        plt.scatter(
            points["x"],
            points["y"],
            s=65,
            color=color,
            label=f"Cluster {cluster_number}",
            zorder=3,
        )

        for route in routes_by_cluster[cluster_number]:
            route_coordinates = coordinates.loc[route]

            plt.plot(
                route_coordinates["x"],
                route_coordinates["y"],
                marker="o",
                markersize=4,
                linewidth=1.2,
                alpha=0.45,
                color=color,
                zorder=2,
            )

    depot = coordinates.loc[DEPOT_NAME]

    plt.scatter(
        depot["x"],
        depot["y"],
        marker="*",
        s=320,
        color="purple",
        label="Depot",
        zorder=4,
    )

    plt.title("Drone Delivery Routes by Cluster")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "delivery_routes.png", dpi=300)
    plt.close()


def plan_routes() -> None:
    """Create capacity-aware delivery routes for each cluster."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (
        coordinates,
        cluster_assignments,
        remaining_demands,
        distance_matrix,
    ) = load_project_data()

    all_delivery_log = []
    all_route_summary = []
    routes_by_cluster = {}

    for cluster_number in sorted(remaining_demands["cluster"].unique()):
        cluster_demands = remaining_demands[
            remaining_demands["cluster"] == cluster_number
        ].copy()

        (
            updated_demands,
            delivery_log,
            route_summary,
            trip_routes,
        ) = plan_cluster_routes(
            cluster_number,
            cluster_demands,
            distance_matrix,
        )

        remaining_demands.loc[
            updated_demands.index,
            ["remaining_medical", "remaining_food"],
        ] = updated_demands[["remaining_medical", "remaining_food"]]

        all_delivery_log.extend(delivery_log)
        all_route_summary.extend(route_summary)
        routes_by_cluster[cluster_number] = trip_routes

    delivery_log_df = pd.DataFrame(all_delivery_log)
    route_summary_df = pd.DataFrame(all_route_summary)

    remaining_output = remaining_demands.reset_index()[
        [
            "point",
            "cluster",
            "medical_supplies",
            "food_supplies",
            "remaining_medical",
            "remaining_food",
        ]
    ]

    remaining_output["total_remaining"] = (
        remaining_output["remaining_medical"]
        + remaining_output["remaining_food"]
    )

    delivery_log_df.to_csv(
        RESULTS_DIR / "delivery_log.csv",
        index=False,
    )
    route_summary_df.to_csv(
        RESULTS_DIR / "route_summary.csv",
        index=False,
    )
    remaining_output.to_csv(
        RESULTS_DIR / "remaining_demands.csv",
        index=False,
    )

    create_delivery_routes_plot(
        coordinates,
        cluster_assignments,
        routes_by_cluster,
    )

    total_remaining = int(remaining_output["total_remaining"].sum())
    total_delivered = int(delivery_log_df["total_delivered"].sum())
    total_distance = float(route_summary_df["total_distance"].sum())

    print("Route planning completed successfully.")
    print(f"Number of drones: {len(routes_by_cluster)}")
    print(f"Number of trips: {len(route_summary_df)}")
    print(f"Total supplies delivered: {total_delivered}")
    print(f"Remaining unmet demand: {total_remaining}")
    print(f"Total travelled distance: {total_distance:.2f}")
    print(f"Result files saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    plan_routes()