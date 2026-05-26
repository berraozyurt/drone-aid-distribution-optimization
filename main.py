from src.cluster_points import cluster_points
from src.generate_data import generate_data
from src.route_planning import plan_routes


def main() -> None:
    """Run the complete humanitarian aid distribution workflow."""
    print("Starting drone-based aid distribution optimization...\n")

    generate_data()
    print()

    cluster_points()
    print()

    plan_routes()

    print("\nWorkflow completed successfully.")


if __name__ == "__main__":
    main()