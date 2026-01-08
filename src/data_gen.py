import numpy as np

def generate_sine_data(n_samples=80, noise_level=0.1):
    """
    Generates a noisy sine wave.
    Formula: y = sin(x) + random_noise
    """
    rng = np.random.RandomState(42)
    
    # Generate X values between 0 and 5
    # sorting is important for plotting lines correctly later
    X = np.sort(5 * rng.rand(n_samples, 1), axis=0)
    
    # Generate y values
    y = np.sin(X).ravel()
    
    # Add noise to targets (every 5th point is very noisy to simulate outliers)
    y[::5] += 3 * (0.5 - rng.rand(16))
    
    print(f"Generated {n_samples} data points.")
    return X, y