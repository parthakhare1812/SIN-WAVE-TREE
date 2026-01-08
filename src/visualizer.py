import matplotlib.pyplot as plt
import os

def plot_comparison(X, y, X_test, predictions, output_file="output/sine_wave_comparison.png"):
    """
    Plots the original noisy data and the model fits.
    """
    print("Generating comparison plot...")
    
    plt.figure(figsize=(14, 8))
    
    # Plot the raw training data
    plt.scatter(X, y, s=20, edgecolor="black", c="darkorange", label="Noisy Data")
    
    # Define styles for the lines
    styles = {
        "Linear Model": {"color": "red", "width": 2, "style": "--"},
        "Tree (Depth 2)": {"color": "cornflowerblue", "width": 3, "style": "-"},
        "Tree (Depth 5)": {"color": "yellowgreen", "width": 3, "style": "-"},
        "Tree (Depth 15)": {"color": "purple", "width": 1, "style": "-"}
    }
    
    # Plot each model's prediction
    for name, y_pred in predictions.items():
        s = styles[name]
        plt.plot(X_test, y_pred, color=s["color"], label=name, linewidth=s["width"], linestyle=s["style"])
        
    plt.xlabel("X (Input)")
    plt.ylabel("y (Output)")
    plt.title("Decision Tree Regressor: The 'Staircase' Effect")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if not os.path.exists("output"):
        os.makedirs("output")
        
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")
    plt.show()