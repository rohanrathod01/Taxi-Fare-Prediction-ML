# ==========================================
# TAXI FARE PREDICTION
# DATA COLLECTION AND DATA ANALYSIS
# DATASET: yellow_tripdata_2025-01.parquet
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Better graph style
sns.set_style("whitegrid")

# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------
df = pd.read_parquet("yellow_tripdata_2025-01.parquet")

# Take sample if dataset is too large
if len(df) > 100000:
    df = df.sample(100000, random_state=42)

print("First 5 rows of dataset:")
print(df.head())

print("\nShape of dataset:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# ------------------------------------------
# 2. KEEP REQUIRED COLUMNS
# ------------------------------------------
required_cols = [
    'tpep_pickup_datetime',
    'tpep_dropoff_datetime',
    'passenger_count',
    'trip_distance',
    'fare_amount',
    'tip_amount',
    'tolls_amount',
    'total_amount'
]

available_cols = [col for col in required_cols if col in df.columns]
df = df[available_cols].copy()

print("\nColumns used for analysis:")
print(df.columns.tolist())

# ------------------------------------------
# 3. DATA CLEANING
# ------------------------------------------
df.dropna(inplace=True)

df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'], errors='coerce')
df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'], errors='coerce')

df.dropna(subset=['tpep_pickup_datetime', 'tpep_dropoff_datetime'], inplace=True)

# Remove unrealistic values
df = df[
    (df['fare_amount'] > 0) &
    (df['fare_amount'] < 200) &
    (df['trip_distance'] > 0) &
    (df['trip_distance'] < 100) &
    (df['passenger_count'] > 0) &
    (df['passenger_count'] <= 6)
]

# ------------------------------------------
# 4. FEATURE ENGINEERING
# ------------------------------------------
df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
df['pickup_day'] = df['tpep_pickup_datetime'].dt.day_name()
df['pickup_month'] = df['tpep_pickup_datetime'].dt.month

df['trip_duration_min'] = (
    (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
)

# Remove invalid durations
df = df[(df['trip_duration_min'] > 0) & (df['trip_duration_min'] < 300)]

print("\nCleaned dataset shape:")
print(df.shape)

print("\nSummary statistics:")
print(df.describe())

# ------------------------------------------
#  GRAPH 1 - Fare Amount Distribution
# ------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df['fare_amount'], bins=40, kde=True)
plt.title("Graph 1: Fare Amount Distribution")
plt.xlabel("Fare Amount")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------
# GRAPH 2 - Trip Distance Distribution
# ------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df['trip_distance'], bins=40, kde=True)
plt.title("Graph 2: Trip Distance Distribution")
plt.xlabel("Trip Distance")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------
#  GRAPH 3 - Passenger Count Distribution
# ------------------------------------------
plt.figure(figsize=(8, 5))
sns.countplot(x='passenger_count', data=df)
plt.title("Graph 3: Passenger Count Distribution")
plt.xlabel("Passenger Count")
plt.ylabel("Trip Count")
plt.show()

# ------------------------------------------
#  GRAPH 4 - Number of Trips by Pickup Hour
# ------------------------------------------
plt.figure(figsize=(10, 5))
sns.countplot(x='pickup_hour', data=df)
plt.title("Graph 4: Number of Trips by Pickup Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Trip Count")
plt.show()

# ------------------------------------------
#  GRAPH 5 - Average Fare by Pickup Hour
# ------------------------------------------
avg_fare_hour = df.groupby('pickup_hour')['fare_amount'].mean()

plt.figure(figsize=(10, 5))
avg_fare_hour.plot(kind='line', marker='o')
plt.title("Graph 5: Average Fare by Pickup Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Fare")
plt.grid(True)
plt.show()

# ------------------------------------------
#  GRAPH 6 - Trips by Day of Week
# ------------------------------------------
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

plt.figure(figsize=(10, 5))
sns.countplot(x='pickup_day', data=df, order=order)
plt.title("Graph 6: Number of Trips by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Trip Count")
plt.xticks(rotation=45)
plt.show()

# ------------------------------------------
#  GRAPH 7 - Average Fare by Day of Week
# ------------------------------------------
avg_fare_day = df.groupby('pickup_day')['fare_amount'].mean().reindex(order)

plt.figure(figsize=(10, 5))
avg_fare_day.plot(kind='bar')
plt.title("Graph 7: Average Fare by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Fare")
plt.xticks(rotation=45)
plt.show()

# ------------------------------------------
#  GRAPH 8 - Fare Amount vs Trip Distance
# ------------------------------------------
sample_df = df.sample(min(5000, len(df)), random_state=42)

plt.figure(figsize=(8, 5))
sns.scatterplot(x='trip_distance', y='fare_amount', data=sample_df, alpha=0.5)
plt.title("Graph 8: Fare Amount vs Trip Distance")
plt.xlabel("Trip Distance")
plt.ylabel("Fare Amount")
plt.show()

# ------------------------------------------
#  GRAPH 9 - Trip Duration Distribution
# ------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df['trip_duration_min'], bins=40, kde=True)
plt.title("Graph 9: Trip Duration Distribution")
plt.xlabel("Trip Duration (minutes)")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------
#  GRAPH 10 - Correlation Heatmap
# ------------------------------------------
numeric_df = df.select_dtypes(include=[np.number])

plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Graph 10: Correlation Heatmap")
plt.show()