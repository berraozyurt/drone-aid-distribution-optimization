# Drone-Based Humanitarian Aid Distribution Optimization

This project simulates drone-based humanitarian aid distribution after an earthquake. Aid demand points are grouped geographically using K-Means clustering, and delivery routes are generated for each drone using a capacity-aware nearest-neighbor routing approach.

The dataset used in this project is synthetically generated with a fixed random seed, allowing the workflow and results to be reproduced consistently.

## Project Workflow

The project consists of three main stages:

1. **Data Generation**
   - Generates one depot and 41 aid demand points.
   - Assigns medical and food supply demands to each point.
   - Calculates the Euclidean distance matrix between all locations.

2. **Geographical Clustering**
   - Applies K-Means clustering using the coordinates of aid demand points.
   - Uses four clusters to group nearby delivery locations.
   - Assigns one drone to each cluster.

3. **Route Planning**
   - Creates delivery trips for each drone.
   - Each drone has a maximum capacity of 30 supply units per trip.
   - When capacity is exhausted, the drone returns to the depot and starts a new trip if demand remains.
   - Routes are selected using a nearest-neighbor heuristic within each cluster.

## Visual Results

### Clustering of Aid Demand Points

![Cluster Map](results/cluster_map.png)

### Drone Delivery Routes

![Drone Delivery Routes](results/delivery_routes.png)

### Elbow Curve

![Elbow Curve](results/elbow_curve.png)

## Results

The generated simulation produces the following results:

| Metric | Value |
| --- | ---: |
| Number of aid demand points | 41 |
| Number of clusters / drones | 4 |
| Total delivery trips | 18 |
| Total supplies delivered | 462 |
| Remaining unmet demand | 0 |
| Total travelled distance | 2803.63 |

## Project Structure

```text
drone-aid-distribution-optimization/
│
├── data/
│   ├── aid_demands.csv
│   ├── cluster_assignments.csv
│   ├── distance_matrix.csv
│   └── point_coordinates.csv
│
├── results/
│   ├── cluster_map.png
│   ├── delivery_log.csv
│   ├── delivery_routes.png
│   ├── elbow_curve.png
│   ├── remaining_demands.csv
│   └── route_summary.csv
│
├── src/
│   ├── __init__.py
│   ├── cluster_points.py
│   ├── generate_data.py
│   └── route_planning.py
│
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## Technologies Used

- Python
- NumPy
- pandas
- scikit-learn
- matplotlib

## Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the complete workflow from the project directory:

```bash
python main.py
```

The generated datasets are saved in the `data/` directory, and the visualizations and route summaries are saved in the `results/` directory.

## Method Note

The routing stage uses a capacity-aware nearest-neighbor heuristic after K-Means clustering. It provides a practical delivery plan for the generated scenario, but it is not intended to guarantee a globally optimal route solution.