import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_gen import generate_sine_data
from src.model import train_models, predict_models
from src.visualizer import plot_comparison

def main():
    # 1. Generate Training Data
    X_train, y_train = generate_sine_data(n_samples=80)
    
    # 2. Train Models
    models = train_models(X_train, y_train)
    
    # 3. Create a smooth X axis for plotting lines
    # We create points from 0.0 to 5.0 with tiny steps (0.01)
    X_test = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]
    
    # 4. Predict
    predictions = predict_models(models, X_test)
    
    # 5. Visualize
    plot_comparison(X_train, y_train, X_test, predictions)

if __name__ == "__main__":
    main()