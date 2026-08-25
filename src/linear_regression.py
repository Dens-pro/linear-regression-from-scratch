
import numpy as np 

class LinearRegression:
    """
    Initialise les éléments de calcul du weight et du bias avec un nombre d'iteration defini à 1000 et un pas d'apprentissage à 0.1.
    Args: learning_rate -> integer
    n_epochs -> integer
    weight -> integer
    biais -> integer 
    return: Cela retourne un integer pour weight et un integer pour bias après leur apprentissage par le modèle
    """
    def __init__(self, learning_rate = 0.01, n_epochs = 1000):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.weight = None 
        self.bias = 0.0
        
    def predict(self, X) -> np.ndarray:
        """
        calcul des prédictions du modèles par lignes
        Args: X
        return: un np.ndarray
        """
        predict = X.dot(self.weight) + self.bias 
        return predict 

    def fit(self, X, y):
        """
        Fonction qui définit l'apprentissage du modèle. 
        Args: X, y 
        return : int 
        """
        self.weight = np.zeros(X.shape[1])
        
        for epoch in range(0, self.n_epochs):
            y_pred = self.predict(X)
            error = y_pred - y 
            mse = np.mean(error**2)
            
            dw = 1/len(y) * X.T.dot(error)
            db = 1/len(y) * sum(error)
    
            self.weight = self.weight - self.learning_rate * dw 
            self.bias = self.bias - self.learning_rate * db 
            
            if epoch % 100 == 0:
                print(f"Pour {epoch} itération(s), la MSE est => {mse:.4f}")



        