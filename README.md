# Taxi Fare Prediction

This project is based on Machine Learning and Data Analysis for Taxi Fare Prediction.

## Project Overview
The main goal of this project is to analyze taxi trip data and understand the factors affecting taxi fare.  
The dataset used in this project is:

`yellow_tripdata_2025-01.parquet`

This project currently focuses on:
- Data Collection
- Data Cleaning
- Data Analysis
- Data Visualization

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Dataset
The dataset used is the NYC Yellow Taxi Trip dataset for January 2025.

Main features used:
- Pickup datetime
- Dropoff datetime
- Passenger count
- Trip distance
- Fare amount
- Tip amount
- Tolls amount
- Total amount

## Steps Performed
1. Loaded the parquet dataset using pandas
2. Sampled the dataset for faster analysis
3. Cleaned missing and invalid values
4. Converted datetime columns into useful features
5. Generated multiple graphs for analysis

## Graphs Included
- Fare Amount Distribution
- Trip Distance Distribution
- Passenger Count Distribution
- Number of Trips by Pickup Hour
- Average Fare by Pickup Hour
- Number of Trips by Day of Week
- Average Fare by Day of Week
- Fare Amount vs Trip Distance
- Trip Duration Distribution
- Correlation Heatmap

## How to Run
Install required libraries:

```bash
py -m pip install -r requirements.txt

Then run:   
```bash
py taxi_fare_analysis.py