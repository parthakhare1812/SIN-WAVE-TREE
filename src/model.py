from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

def train_models(X, y):
    """
    Trains multiple models to compare how they fit the curve.
    """
    print("Training models...")
    
    # 1. Linear Regression (The control group)
    regr_linear = LinearRegression()
    regr_linear.fit(X, y)
    
    # 2. Shallow Tree (Underfitting)
    # max_depth=2 means it can only make roughly 4 decisions
    regr_1 = DecisionTreeRegressor(max_depth=2)
    regr_1.fit(X, y)
    
    # 3. Optimized Tree (Good Fit)
    regr_2 = DecisionTreeRegressor(max_depth=5)
    regr_2.fit(X, y)

    # 4. Deep Tree (Overfitting)
    # max_depth=15 allows it to memorize the noise
    regr_3 = DecisionTreeRegressor(max_depth=15)
    regr_3.fit(X, y)
    
    return {
        "Linear Model": regr_linear,
        "Tree (Depth 2)": regr_1,
        "Tree (Depth 5)": regr_2,
        "Tree (Depth 15)": regr_3
    }

def predict_models(models, X_test):
    """
    Runs predictions for all trained models.
    """
    predictions = {}
    for name, model in models.items():
        predictions[name] = model.predict(X_test)
    return predictions