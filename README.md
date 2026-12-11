# Smart Plant Watering Scheduler

An academic AI desktop application that predicts whether plants need watering and searches for a watering order using simulated annealing.

## Features

- Binary classification using a perceptron implemented from scratch in Python.
- CSV dataset loading, feature scaling, and an 80/20 training/test split.
- Model evaluation with accuracy, mean squared error (MSE), and learning curves.
- Interactive garden visualization and plant entry using Tkinter.
- Simulated annealing for ordering selected plants using a cost function that accounts for travel distance, missed plants, and extra watering. The current search swaps the order of the chosen plants rather than changing which plants are selected.

## Technologies

Python 3, Tkinter, Perceptron, Simulated Annealing, CSV.

## Getting Started

Install Python 3 with Tkinter support. No third-party Python packages are required. On some Linux distributions Tkinter must be installed separately.

```bash
python main.py
```

1. Click **Load Dataset** and select `data.csv`.
2. Enter plant information and coordinates, then click **Add Plant**.
3. Optionally select a random subset of existing plants with **Generate Random**.
4. Click **Run Prediction** to classify plants and **Run Optimization** to search for a watering order.
5. Use **Show Learning Curve** and **Model Evaluation** to inspect model performance.

## Dataset

The included CSV contains 100 records and four columns: `soil_moisture`, `last_watered`, `plant_type`, and `needs_water`. Plant types are encoded as 0 (cactus), 1 (flower), and 2 (herb). The target is binary (0 or 1).

## Project Structure

```text
main.py        # Desktop interface, data loading, evaluation and optimization
Perceptron.py  # Perceptron classifier
Plant.py       # Plant data model
data.csv       # Input dataset
README.md      # Documentation
```

## Scope

This is an educational simulation, not a deployed irrigation controller. The classifier is evaluated on a single sequential train/test split, and simulated annealing provides a heuristic solution rather than a guaranteed global optimum.
