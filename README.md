## Regression Lineaire "from scratch"
Ce projet consistait à coder seul une régression linéaire à partir de zéro avec numpy. L'idée est de découvrir et comprendre ce qui se passe sous le capot.
### Concept 
Pour une fonction linéaire de la forme `ÿ = wx + b`, il faut calculer la perte moyenne (MSE), qui sert ensuite à calculer les gradients *`dw`* et *`db`* des paramètres que le modèle apprend. Ces gradients indiquent comment ajuster *`w`* et *`b`* à chaque itération pour réduire l'erreur. 
### Structure du projet 
RegLin-from-scratch/ 
|___src/linear_regression.py 
|___main.py 
|___tests/test_linear_regression.py
|___README.md 

### Pour l'installation 
```bash 
git clone <url du repo> 
pip install -r requirements.txt
``` 
### Pour l'utilisation 
```bash 
python main.py
```
### Pour le test 
```bash 
python -m pytest
``` 
