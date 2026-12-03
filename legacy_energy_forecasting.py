"""
Smart AI-Based Energy Consumption Forecasting and Optimization Using Machine Learning
==================================================================================

This script implements a complete energy consumption forecasting and optimization
system using machine learning. It includes data preprocessing, exploratory data
analysis (EDA), LSTM-based forecasting, and K-Means clustering for pattern 
identification and optimization suggestions.

Author: AI Assistant
Date: 2025-04-10
"""

# Import necessary libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout #:ignore
import warnings
from datetime import datetime, timedelta
import requests
import io
import urllib.request
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.dates as mdates
from math import sqrt
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('ggplot')
sns.set_style('whitegrid')
colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)

class EnergyForecasting:
    """
    Main class for energy consumption forecasting and optimization.
    
    This class handles all aspects of the project including:
    - Data loading and preprocessing
    - Exploratory data analysis (EDA)
    - LSTM model for time series forecasting
    - Clustering for pattern recognition
    - Optimization suggestions
    """
    
    def __init__(self, data_path=None):
        """
        Initialize the EnergyForecasting class.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the energy consumption data. If None, data will be downloaded from UCI repository.
        """
        self.data_path = data_path
        self.data = None
        self.preprocessed_data = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.cluster_model = None
        self.pca = None
        self.n_steps = 24  # Default prediction window (24 hours)
        
        # Create directory for saving models and figures
        os.makedirs('models', exist_ok=True)
        os.makedirs('figures', exist_ok=True)
        
    def load_data(self):
        """
        Load energy consumption data.
        
        If data_path is provided, it loads data from the given path.
        Otherwise, it downloads data from the UCI Machine Learning Repository.
        """
        print("Loading data...")
        
        if self.data_path:
            if self.data_path.endswith('.csv'):
                self.data = pd.read_csv(self.data_path)
            else:
                self.data = pd.read_excel(self.data_path)
            print(f"Data loaded from {self.data_path}")
        else:
            # Download UCI Individual household electric power consumption dataset
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
            print(f"Downloading data from {url}...")
            
            try:
                # Download the data
                data_file = "household_power_consumption.txt"
                urllib.request.urlretrieve(url, "household_power_consumption.zip")
                
                # Read the data with specific parsing parameters for this dataset
                self.data = pd.read_csv(
                    "household_power_consumption.zip", 
                    sep=';', 
                    low_memory=False,
                    na_values=['?']
                )
                self.data['datetime'] = pd.to_datetime(
                    self.data['Date'] + ' ' + self.data['Time'], format='%d/%m/%Y %H:%M:%S')
                self.data = self.data.drop(columns=['Date', 'Time'])
                print("Data downloaded and loaded successfully.")
            except Exception as e:
                print(f"Error downloading data: {e}")
                print("Loading sample data instead...")
                # Generate sample data if download fails
                self.generate_sample_data()
        
        print(f"Data shape: {self.data.shape}")
        print("First few rows of the data:")
        print(self.data.head())
        
    def generate_sample_data(self):
        """
        Generate sample time series data if download fails.
        """
        print("Generating sample energy consumption data...")
        
        # Create date range for the past 2 years with hourly frequency
        end_date = datetime.now()
        start_date = end_date - timedelta(days=2*365)
        date_range = pd.date_range(start=start_date, end=end_date, freq='h')
        
        # Generate synthetic power consumption data
        np.random.seed(42)  # For reproducibility
        n = len(date_range)
        
        # Base load with daily patterns
        base_load = 1.5 + 0.5 * np.sin(np.linspace(0, n, n) * (2 * np.pi / 24))
        
        # Weekly patterns (weekends have different patterns)
        weekly_pattern = 0.3 * np.sin(np.linspace(0, n, n) * (2 * np.pi / (24 * 7)))
        
        # Seasonal patterns (yearly)
        seasonal_pattern = 0.8 * np.sin(np.linspace(0, n, n) * (2 * np.pi / (24 * 365)))
        
        # Random noise
        noise = 0.2 * np.random.randn(n)
        
        # Combine all patterns
        global_active_power = base_load + weekly_pattern + seasonal_pattern + noise
        global_active_power = np.maximum(global_active_power, 0.1)  # Ensure no negative values
        
        # Create the dataframe
        self.data = pd.DataFrame({
            'datetime': date_range,
            'Global_active_power': global_active_power,
            'Global_reactive_power': global_active_power * 0.4 + 0.1 * np.random.randn(n),
            'Voltage': 235 + 10 * np.random.randn(n),
            'Global_intensity': global_active_power * 4.5 + 0.5 * np.random.randn(n),
            'Sub_metering_1': global_active_power * 0.3 + 0.1 * np.random.randn(n),
            'Sub_metering_2': global_active_power * 0.4 + 0.15 * np.random.randn(n),
            'Sub_metering_3': global_active_power * 0.2 + 0.05 * np.random.randn(n)
        })
        
        print("Sample data generated successfully.")

    def preprocess_data(self):
        """
        Preprocess the energy consumption data:
        - Handle missing values
        - Convert datetime columns
        - Create time-based features
        - Normalize/scale features
        """
        print("\nPreprocessing data...")
        
        # Make a copy of the original data
        processed_data = self.data.copy()
        
        # Check if datetime column exists, if not create it
        if 'datetime' not in processed_data.columns:
            # Try common datetime column names
            datetime_cols = ['Date', 'Time', 'Timestamp', 'date', 'time', 'timestamp']
            found = False
            
            for col in datetime_cols:
                if col in processed_data.columns:
                    processed_data['datetime'] = pd.to_datetime(processed_data[col])
                    found = True
                    break
            
            if not found and 'Date' in processed_data.columns and 'Time' in processed_data.columns:
                # Combine Date and Time columns if they exist
                processed_data['datetime'] = pd.to_datetime(processed_data['Date'] + ' ' + processed_data['Time'])
                found = True
            
            if not found:
                print("Warning: No datetime column found. Creating a timestamp index.")
                processed_data['datetime'] = pd.date_range(
                    start=datetime(2020, 1, 1), 
                    periods=len(processed_data), 
                    freq='h'
                )
        
        # Convert datetime to pandas datetime if it's not already
        if not pd.api.types.is_datetime64_any_dtype(processed_data['datetime']):
            processed_data['datetime'] = pd.to_datetime(processed_data['datetime'])
        
        # Set datetime as index
        processed_data.set_index('datetime', inplace=True)
        
        # Identify the main energy consumption column
        energy_cols = [col for col in processed_data.columns if 
                     any(term in col.lower() for term in ['power', 'energy', 'consumption', 'kwh', 'active'])]
        
        if not energy_cols:
            print("Warning: No energy consumption column detected. Using the first numeric column.")
            numeric_cols = processed_data.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                self.main_feature = numeric_cols[0]
            else:
                raise ValueError("No numeric columns found in the dataset.")
        else:
            self.main_feature = energy_cols[0]
        
        print(f"Main energy consumption feature identified: {self.main_feature}")
        
        # Handle missing values
        print(f"Missing values before handling: {processed_data[self.main_feature].isna().sum()}")
        
        # Fill missing values with forward fill and then backward fill
        processed_data[self.main_feature] = processed_data[self.main_feature].ffill()
        processed_data[self.main_feature] = processed_data[self.main_feature].bfill()
        
        print(f"Missing values after handling: {processed_data[self.main_feature].isna().sum()}")
        
        # Resample to hourly data if the frequency is higher
        if len(processed_data) > 24 * 365 * 3:  # If we have more than 3 data points per hour for a year
            print("Resampling data to hourly frequency...")
            processed_data = processed_data.resample('h').mean()
        
        # Add time-based features
        processed_data['hour'] = processed_data.index.hour
        processed_data['day'] = processed_data.index.day
        processed_data['month'] = processed_data.index.month
        processed_data['year'] = processed_data.index.year
        processed_data['day_of_week'] = processed_data.index.dayofweek
        processed_data['is_weekend'] = processed_data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        
        # Keep only selected features for modeling
        self.features = ['hour', 'day', 'month', 'day_of_week', 'is_weekend', self.main_feature]
        processed_data = processed_data[self.features]
        
        # Store the preprocessed data
        self.preprocessed_data = processed_data
        
        print("Data preprocessing completed.")
        print(f"Preprocessed data shape: {self.preprocessed_data.shape}")
        print("First few rows of preprocessed data:")
        print(self.preprocessed_data.head())
        
    def perform_eda(self):
        """
        Perform exploratory data analysis (EDA) on the preprocessed data.
        """
        print("\nPerforming exploratory data analysis...")
        
        if self.preprocessed_data is None:
            print("No preprocessed data available. Please run preprocess_data() first.")
            return
        
        # Set up figures directory
        os.makedirs('figures', exist_ok=True)
        
        # 1. Plot time series of energy consumption
        plt.figure(figsize=(15, 6))
        plt.plot(self.preprocessed_data[self.main_feature], color=colors[0])
        plt.title(f'Energy Consumption Time Series ({self.main_feature})', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Energy Consumption', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/time_series_plot.png')
        plt.close()
        print("✅ Time series plot created")
        
        # 2. Distribution of energy consumption
        plt.figure(figsize=(12, 6))
        sns.histplot(self.preprocessed_data[self.main_feature], bins=50, kde=True, color=colors[1])
        plt.title(f'Distribution of Energy Consumption ({self.main_feature})', fontsize=14)
        plt.xlabel('Energy Consumption', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/distribution_plot.png')
        plt.close()
        print("✅ Distribution plot created")
        
        # 3. Energy consumption by hour of day
        plt.figure(figsize=(12, 6))
        hourly_consumption = self.preprocessed_data.groupby('hour')[self.main_feature].mean()
        plt.bar(hourly_consumption.index, hourly_consumption.values, color=colors[2])
        plt.title('Average Energy Consumption by Hour of Day', fontsize=14)
        plt.xlabel('Hour of Day', fontsize=12)
        plt.ylabel('Average Energy Consumption', fontsize=12)
        plt.xticks(range(0, 24))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/hourly_consumption.png')
        plt.close()
        print("✅ Hourly consumption plot created")
        
        # 4. Energy consumption by day of week
        plt.figure(figsize=(12, 6))
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_consumption = self.preprocessed_data.groupby('day_of_week')[self.main_feature].mean()
        plt.bar(days, daily_consumption.values, color=colors[3])
        plt.title('Average Energy Consumption by Day of Week', fontsize=14)
        plt.xlabel('Day of Week', fontsize=12)
        plt.ylabel('Average Energy Consumption', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/daily_consumption.png')
        plt.close()
        print("✅ Daily consumption plot created")
        
        # 5. Energy consumption by month
        plt.figure(figsize=(12, 6))
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_consumption = self.preprocessed_data.groupby('month')[self.main_feature].mean()
        plt.bar(months, monthly_consumption.values, color=colors[4])
        plt.title('Average Energy Consumption by Month', fontsize=14)
        plt.xlabel('Month', fontsize=12)
        plt.ylabel('Average Energy Consumption', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/monthly_consumption.png')
        plt.close()
        print("✅ Monthly consumption plot created")
        
        # 6. Weekday vs Weekend comparison
        plt.figure(figsize=(10, 6))
        weekend_comparison = self.preprocessed_data.groupby('is_weekend')[self.main_feature].mean()
        plt.bar(['Weekday', 'Weekend'], weekend_comparison.values, color=[colors[0], colors[1]])
        plt.title('Average Energy Consumption: Weekday vs Weekend', fontsize=14)
        plt.xlabel('Day Type', fontsize=12)
        plt.ylabel('Average Energy Consumption', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/weekday_weekend_comparison.png')
        plt.close()
        print("✅ Weekday/weekend comparison plot created")
        
        # 7. Heatmap of hourly consumption by day of week
        plt.figure(figsize=(14, 8))
        pivot_data = self.preprocessed_data.pivot_table(
            values=self.main_feature, 
            index='day_of_week', 
            columns='hour', 
            aggfunc='mean'
        )
        sns.heatmap(pivot_data, cmap=custom_cmap, annot=False, fmt='.2f', linewidths=0.5)
        plt.title('Energy Consumption Heatmap by Hour and Day of Week', fontsize=14)
        plt.xlabel('Hour of Day', fontsize=12)
        plt.ylabel('Day of Week', fontsize=12)
        plt.yticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], days)
        plt.tight_layout()
        plt.savefig('figures/heatmap_hourly_daily.png')
        plt.close()
        print("✅ Hourly consumption heatmap created")
        
        # Calculate basic statistics
        stats = self.preprocessed_data[self.main_feature].describe()
        with open('figures/statistics.txt', 'w') as f:
            f.write(f"Statistics for {self.main_feature}:\n")
            f.write(str(stats))
        
        print("\nEDA completed. All plots saved to the 'figures' directory.")
    
    def create_sequences(self, data, n_steps):
        """
        Create input sequences for LSTM model.
        
        Parameters:
        -----------
        data : numpy.ndarray
            The input data array.
        n_steps : int
            The number of time steps to use as input features.
            
        Returns:
        --------
        numpy.ndarray
            Input sequences.
        numpy.ndarray
            Target values.
        """
        X, y = [], []
        for i in range(len(data) - n_steps):
            X.append(data[i:i+n_steps])
            y.append(data[i+n_steps])
        return np.array(X), np.array(y)
    
    def prepare_data_for_lstm(self):
        """
        Prepare data for LSTM model by scaling and creating sequences.
        """
        print("\nPreparing data for LSTM model...")
        
        # Extract the target variable (energy consumption)
        data = self.preprocessed_data[self.main_feature].values.reshape(-1, 1)
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(data)
        
        # Determine the split point (80% train, 20% test)
        split_idx = int(len(scaled_data) * 0.8)
        train_data = scaled_data[:split_idx]
        test_data = scaled_data[split_idx:]
        
        # Create sequences for training and testing
        self.X_train, self.y_train = self.create_sequences(train_data, self.n_steps)
        self.X_test, self.y_test = self.create_sequences(test_data, self.n_steps)
        
        # Reshape input data for LSTM [samples, timesteps, features]
        self.X_train = self.X_train.reshape((self.X_train.shape[0], self.X_train.shape[1], 1))
        self.X_test = self.X_test.reshape((self.X_test.shape[0], self.X_test.shape[1], 1))
        
        print(f"X_train shape: {self.X_train.shape}")
        print(f"y_train shape: {self.y_train.shape}")
        print(f"X_test shape: {self.X_test.shape}")
        print(f"y_test shape: {self.y_test.shape}")
        
        print("Data preparation for LSTM completed.")
        
    def build_lstm_model(self):
        """
        Build and train an LSTM model for time series forecasting.
        """
        print("\nBuilding and training LSTM model...")
        
        if self.X_train is None or self.y_train is None:
            print("Training data not prepared. Please run prepare_data_for_lstm() first.")
            return
        
        # Build the LSTM model
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(self.n_steps, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))
        
        # Compile the model
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Display model summary
        model.summary()
        
        # Train the model
        history = model.fit(
            self.X_train, self.y_train,
            epochs=10,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )
        
        # Save the model
        model.save('models/lstm_model.h5')
        self.model = model
        
        # Plot training history
        plt.figure(figsize=(12, 6))
        plt.plot(history.history['loss'], label='Train Loss', color=colors[0])
        plt.plot(history.history['val_loss'], label='Validation Loss', color=colors[1])
        plt.title('LSTM Model Training History', fontsize=14)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss (MSE)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/lstm_training_history.png')
        plt.close()
        
        print("LSTM model built, trained, and saved.")
        
    def evaluate_forecast(self):
        """
        Evaluate the LSTM forecasting model and visualize predictions.
        """
        print("\nEvaluating forecasting model...")
        
        if self.model is None:
            print("No trained model available. Please run build_lstm_model() first.")
            return
        
        # Generate predictions
        y_pred = self.model.predict(self.X_test)
        
        # Inverse transform the predictions and actual values to original scale
        y_pred_inv = self.scaler.inverse_transform(y_pred)
        y_test_inv = self.scaler.inverse_transform(self.y_test)
        
        # Calculate error metrics
        mse = mean_squared_error(y_test_inv, y_pred_inv)
        rmse = sqrt(mse)
        mae = mean_absolute_error(y_test_inv, y_pred_inv)
        
        print(f"Mean Squared Error (MSE): {mse:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.4f}")
        
        # Plot actual vs predicted values
        plt.figure(figsize=(15, 6))
        plt.plot(y_test_inv, label='Actual', color=colors[0])
        plt.plot(y_pred_inv, label='Predicted', color=colors[1])
        plt.title('Energy Consumption: Actual vs Predicted', fontsize=14)
        plt.xlabel('Time Steps', fontsize=12)
        plt.ylabel('Energy Consumption', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/forecast_evaluation.png')
        plt.close()
        
        # Plot histogram of errors
        plt.figure(figsize=(12, 6))
        errors = y_test_inv.flatten() - y_pred_inv.flatten()
        sns.histplot(errors, bins=50, kde=True, color=colors[2])
        plt.title('Forecast Error Distribution', fontsize=14)
        plt.xlabel('Error', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/error_distribution.png')
        plt.close()
        
        # Store the metrics in a file
        with open('figures/forecast_metrics.txt', 'w') as f:
            f.write(f"Forecasting Model Evaluation Metrics:\n")
            f.write(f"Mean Squared Error (MSE): {mse:.4f}\n")
            f.write(f"Root Mean Squared Error (RMSE): {rmse:.4f}\n")
            f.write(f"Mean Absolute Error (MAE): {mae:.4f}\n")
        
        print("Forecast evaluation completed.")
        
    def perform_clustering(self, n_clusters=3):
        """
        Perform clustering on the energy consumption patterns to identify usage behaviors.
        
        Parameters:
        -----------
        n_clusters : int, default=3
            The number of clusters to form.
        """
        print(f"\nPerforming clustering with {n_clusters} clusters...")
        
        # Extract features for clustering
        # We'll use daily patterns for each day
        if 'hour' not in self.preprocessed_data.columns:
            print("Required features for clustering not found. Please run preprocess_data() first.")
            return
        
        # Create a pivot table with hours as columns and days as rows
        pivot_df = self.preprocessed_data.reset_index()
        pivot_df['date'] = pivot_df['datetime'].dt.date
        daily_patterns = pivot_df.pivot_table(
            index='date',
            columns='hour', 
            values=self.main_feature,
            aggfunc='mean'
        )
        
        # Fill any missing values
        daily_patterns = daily_patterns.ffill().bfill()
        
        # Scale the data for clustering
        scaler = StandardScaler()
        scaled_patterns = scaler.fit_transform(daily_patterns)
        
        # Apply PCA for visualization (reduce to 2 dimensions)
        self.pca = PCA(n_components=2)
        reduced_patterns = self.pca.fit_transform(scaled_patterns)
        
        # Perform K-Means clustering
        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = self.cluster_model.fit_predict(scaled_patterns)
        
        # Add cluster information to the daily patterns dataframe
        daily_patterns['cluster'] = clusters
        
        # Calculate the silhouette score
        silhouette = silhouette_score(scaled_patterns, clusters)
        print(f"Silhouette Score: {silhouette:.4f}")
        
        # Save the clustering model
        joblib.dump(self.cluster_model, 'models/kmeans_model.pkl')
        
        # Visualize the clusters
        plt.figure(figsize=(12, 8))
        for i in range(n_clusters):
            plt.scatter(
                reduced_patterns[clusters == i, 0],
                reduced_patterns[clusters == i, 1],
                label=f'Cluster {i+1}',
                color=colors[i % len(colors)],
                alpha=0.7
            )
            
        plt.title('Energy Consumption Pattern Clusters (PCA Reduced)', fontsize=14)
        plt.xlabel('Principal Component 1', fontsize=12)
        plt.ylabel('Principal Component 2', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/consumption_clusters.png')
        plt.close()
        
        # Visualize the average pattern for each cluster
        plt.figure(figsize=(15, 10))
        
        for i in range(n_clusters):
            cluster_data = daily_patterns[daily_patterns['cluster'] == i].mean(axis=0)[:-1]  # Exclude cluster column
            plt.subplot(n_clusters, 1, i+1)
            plt.plot(cluster_data.index, cluster_data.values, color=colors[i % len(colors)], linewidth=2)
            plt.title(f'Cluster {i+1} Average Daily Pattern', fontsize=12)
            plt.ylabel('Energy Consumption', fontsize=10)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('figures/cluster_patterns.png')
        plt.close()
        
        # Count the number of days in each cluster
        cluster_counts = daily_patterns['cluster'].value_counts().sort_index()
        
        # Plot the distribution of clusters
        plt.figure(figsize=(10, 6))
        plt.bar(
            [f'Cluster {i+1}' for i in range(n_clusters)],
            cluster_counts.values,
            color=[colors[i % len(colors)] for i in range(n_clusters)]
        )
        plt.title('Number of Days in Each Cluster', fontsize=14)
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('figures/cluster_distribution.png')
        plt.close()
        
        # Store the cluster information
        self.cluster_info = daily_patterns
        
        print("Clustering completed.")
        
    def generate_optimization_suggestions(self):
        """
        Generate energy optimization suggestions based on the clustering results.
        """
        print("\nGenerating optimization suggestions...")
        
        if self.cluster_model is None or not hasattr(self, 'cluster_info'):
            print("No clustering results available. Please run perform_clustering() first.")
            return
        
        # Analyze each cluster
        cluster_centers = self.cluster_model.cluster_centers_
        n_clusters = len(cluster_centers)
        
        # Create a file for optimization suggestions
        with open('figures/optimization_suggestions.txt', 'w') as f:
            f.write("ENERGY CONSUMPTION OPTIMIZATION SUGGESTIONS\n")
            f.write("=========================================\n\n")
            
            for i in range(n_clusters):
                f.write(f"CLUSTER {i+1} ANALYSIS:\n")
                f.write("-----------------\n")
                
                # Get the average pattern for this cluster
                cluster_pattern = self.cluster_info[self.cluster_info['cluster'] == i].mean(axis=0)[:-1]
                
                # Find peak hours (top 3 hours with highest consumption)
                peak_hours = cluster_pattern.sort_values(ascending=False).index[:3]
                peak_hours_str = ", ".join([f"{int(h)}:00" for h in peak_hours])
                
                f.write(f"Peak consumption hours: {peak_hours_str}\n")
                
                # Find off-peak hours (3 hours with lowest consumption)
                off_peak_hours = cluster_pattern.sort_values().index[:3]
                off_peak_hours_str = ", ".join([f"{int(h)}:00" for h in off_peak_hours])
                
                f.write(f"Lowest consumption hours: {off_peak_hours_str}\n")
                
                # Calculate average consumption
                avg_consumption = cluster_pattern.mean()
                f.write(f"Average hourly consumption: {avg_consumption:.4f}\n")
                
                # Calculate potential savings
                peak_avg = cluster_pattern[peak_hours].mean()
                off_peak_avg = cluster_pattern[off_peak_hours].mean()
                potential_saving = (peak_avg - off_peak_avg) * len(peak_hours)
                potential_saving_percentage = (potential_saving / (cluster_pattern.sum())) * 100
                
                f.write(f"Potential daily saving if peak consumption is reduced to average: {potential_saving:.4f} units ({potential_saving_percentage:.2f}%)\n")
                
                # Generate specific optimization suggestions
                f.write("\nOPTIMIZATION SUGGESTIONS:\n")
                
                if peak_avg > 1.5 * avg_consumption:
                    f.write("1. HIGH PEAK ALERT: Your peak consumption is significantly higher than your average. Consider:\n")
                    f.write("   - Shifting energy-intensive activities from peak hours to off-peak hours\n")
                    f.write("   - Installing energy storage systems to store energy during off-peak and use during peak hours\n")
                    f.write("   - Implementing automated load management systems\n")
                else:
                    f.write("1. MODERATE PEAK USAGE: Your peak consumption is relatively balanced. Consider:\n")
                    f.write("   - Further optimizing by scheduling high-consumption activities during off-peak hours\n")
                    f.write("   - Monitoring for unexpected consumption spikes\n")
                
                # Check if there are significant differences between consecutive hours (rapid changes)
                hourly_diff = abs(cluster_pattern.diff()).dropna()
                max_hourly_change = hourly_diff.max()
                max_change_hour = hourly_diff.idxmax()
                
                if max_hourly_change > 0.25 * avg_consumption:
                    next_hour = int((max_change_hour + 1) % 24)
                    f.write(f"2. RAPID CONSUMPTION CHANGE: Significant change detected between hour {int(max_change_hour)}:00 and {next_hour}:00. Consider:\n")
                    f.write("   - Implementing a more gradual transition of energy usage\n")
                    f.write("   - Checking for equipment that may be causing this rapid change\n")
                else:
                    f.write("2. STABLE CONSUMPTION PATTERN: Your consumption changes gradually throughout the day. Continue monitoring for sudden changes.\n")
                
                # Check overall consumption level compared to other clusters
                all_clusters_avg = [self.cluster_info[self.cluster_info['cluster'] == c].mean(axis=0)[:-1].mean() for c in range(n_clusters)]
                overall_rank = sorted(all_clusters_avg, reverse=True).index(avg_consumption) + 1
                
                if overall_rank == 1:
                    f.write("3. HIGH OVERALL CONSUMPTION: This cluster has the highest average consumption among all clusters. Consider:\n")
                    f.write("   - Performing an energy audit to identify major consumption sources\n")
                    f.write("   - Upgrading to more energy-efficient appliances and equipment\n")
                    f.write("   - Implementing comprehensive energy management strategies\n")
                elif overall_rank == n_clusters:
                    f.write("3. EFFICIENT CONSUMPTION PATTERN: This cluster has the lowest average consumption among all clusters. Continue:\n")
                    f.write("   - Maintaining current energy-saving practices\n")
                    f.write("   - Looking for additional minor optimizations\n")
                else:
                    f.write("3. MODERATE CONSUMPTION LEVEL: This cluster has average consumption compared to other patterns. Consider:\n")
                    f.write("   - Learning from your lower consumption days\n")
                    f.write("   - Setting goals to shift more days to your most efficient cluster patterns\n")
                
                f.write("\n\n")
        
        print("Optimization suggestions generated and saved to figures/optimization_suggestions.txt")
        
    def forecast_future_consumption(self, days_ahead=7):
        """
        Forecast future energy consumption for the specified number of days.
        
        Parameters:
        -----------
        days_ahead : int, default=7
            Number of days to forecast ahead.
        """
        print(f"\nForecasting energy consumption for {days_ahead} days ahead...")
        
        if self.model is None:
            print("No trained model available. Please run build_lstm_model() first.")
            return
        
        # Get the most recent data points
        recent_data = self.preprocessed_data[self.main_feature].values[-self.n_steps:].reshape(-1, 1)
        recent_scaled = self.scaler.transform(recent_data)
        
        # Initialize array for storing predictions
        predictions = []
        current_batch = recent_scaled.reshape((1, self.n_steps, 1))
        
        # Generate predictions one by one
        for i in range(days_ahead * 24):  # Assuming hourly data, predict for days_ahead days
            # Get the prediction for the next hour
            next_pred = self.model.predict(current_batch)[0]
            predictions.append(next_pred)
            
            # Update the batch to include the prediction and drop the oldest value
            current_batch = np.append(current_batch[:, 1:, :], [[next_pred]], axis=1)
        
        # Convert the scaled predictions back to the original scale
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        # Create a date range for the forecast period
        last_date = self.preprocessed_data.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(hours=1), periods=len(predictions), freq='h')
        
        # Create a dataframe with the forecasts
        forecast_df = pd.DataFrame({
            'datetime': forecast_dates,
            'forecast': predictions.flatten()
        })
        forecast_df.set_index('datetime', inplace=True)
        
        # Plot the historical data and the forecast
        plt.figure(figsize=(15, 6))
        
        # Plot historical data (last 7 days)
        historical_data = self.preprocessed_data[self.main_feature][-7*24:]
        plt.plot(historical_data.index, historical_data.values, 
                 label='Historical', color=colors[0])
        
        # Plot forecast
        plt.plot(forecast_df.index, forecast_df['forecast'], 
                 label='Forecast', color=colors[1], linestyle='--')
        
        # Add a vertical line separating historical data from forecast
        plt.axvline(x=last_date, color='r', linestyle='-', alpha=0.7)
        plt.text(last_date, plt.ylim()[1]*0.9, 'Now', color='r', ha='right')
        
        plt.title(f'Energy Consumption Forecast for Next {days_ahead} Days', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Energy Consumption', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('figures/consumption_forecast.png')
        plt.close()
        
        # Save the forecast to a CSV file
        forecast_df.to_csv('figures/energy_forecast.csv')
        
        # Calculate daily forecasts
        daily_forecast = forecast_df.resample('D').mean()
        
        # Plot daily forecast
        plt.figure(figsize=(12, 6))
        plt.bar(
            [d.strftime('%Y-%m-%d') for d in daily_forecast.index], 
            daily_forecast['forecast'],
            color=colors[2]
        )
        plt.title(f'Daily Average Energy Consumption Forecast', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Average Energy Consumption', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('figures/daily_consumption_forecast.png')
        plt.close()
        
        print("Forecasting completed. Results saved to figures directory.")
        
    def run_complete_analysis(self):
        """
        Run the complete analysis pipeline.
        """
        print("Starting complete energy consumption analysis...")
        
        # Step 1: Load data
        self.load_data()
        
        # Step 2: Preprocess data
        self.preprocess_data()
        
        # Step 3: Perform EDA
        self.perform_eda()
        
        # Step 4: Prepare data for LSTM
        self.prepare_data_for_lstm()
        
        # Step 5: Build and train LSTM model
        self.build_lstm_model()
        
        # Step 6: Evaluate the forecast
        self.evaluate_forecast()
        
        # Step 7: Perform clustering
        self.perform_clustering(n_clusters=3)
        
        # Step 8: Generate optimization suggestions
        self.generate_optimization_suggestions()
        
        # Step 9: Forecast future consumption
        self.forecast_future_consumption(days_ahead=7)
        
        print("\nComplete analysis finished successfully!")
        print("All results have been saved to the 'figures' directory.")
        print("Models have been saved to the 'models' directory.")

# Example usage when script is run directly
if __name__ == "__main__":
    # Create an instance of the EnergyForecasting class
    energy_forecaster = EnergyForecasting()
    
    # Run the complete analysis
    energy_forecaster.run_complete_analysis()