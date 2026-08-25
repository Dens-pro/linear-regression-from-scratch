import numpy as np 
from src.linear_regression import LinearRegression

np.random.seed(42) # pour la reproductibilité

# génération de données syntétiques bruitées pour tester le modèle
X = np.random.rand(100, 1) * 10 
y = 3 * X.squeeze() + 5 + np.random.randn(100) * 2 

model = LinearRegression()
model.fit(X, y) # phase d'entrainement 

print(f"Valeur de weight: {model.weight}") 
print(f"Valeur du bias: {model.bias}")

