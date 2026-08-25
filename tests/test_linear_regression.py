import numpy as np 
from src.linear_regression import LinearRegression

# La fonction qui teste notre code et assure la convergence du modèle 
def test_convergence_model():
    X = np.random.rand(10, 1) * 10 
    y = 2 * X.squeeze() 
    model = LinearRegression()
    model.fit(X, y)
    assert abs(model.weight[0] - 2.0) < 0.1
    assert abs(model.bias - 0.0) < 0.1 
    