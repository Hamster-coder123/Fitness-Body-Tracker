import numpy as np
import os 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import SVC
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pycaret
# from pycaret.classification import setup,compare_models
import pandas as pd
import lightgbm as lgbm 
from lightgbm import LGBMClassifier
from flaml import AutoML




path = "Fitness_Trainer\data"

X = np.load(os.path.join(path, "X.npy"))
y = np.load(os.path.join(path, "y.npy"))



df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
df["target_column"] = y  # Add target as last column

x_train, x_test, y_train, y_test = train_test_split(X,y,test_size= 0.2)

# automl = AutoML()

# # Train
# automl.fit(X_train=x_train, y_train=y_train, task="classification", time_budget=300)

# # Predict
# y_pred = automl.predict(x_test)
# print("Best model:", automl.model.estimator)



lgbmmodel = LGBMClassifier(colsample_bytree=0.16825810645092848,
               learning_rate=0.22322814076001263, max_bin=31,
               min_child_samples=5, n_estimators=119, n_jobs=-1, num_leaves=542,
               reg_alpha=0.0030765362612518886, reg_lambda=0.018751214593936007,
               verbose=-1)

lgbmmodel.fit(x_train, y_train)

y_predictions = lgbmmodel.predict(x_test)

accuracy = accuracy_score(y_test, y_predictions)

print(accuracy)
# print(X, y) 

# svmmodel =  SVC(
#         kernel='rbf',            # Radial basis function kernel
#         C=1.0,                   # Regularization parameter
#         gamma='scale',           # Kernel coefficient
#         random_state=42
# )

# svmmodel.fit(x_train, y_train)

# y_predictions = svmmodel.predict(x_test)

# accuracy = accuracy_score(y_test, y_predictions)




# Compute confusion matrix
cm = confusion_matrix(y_test, y_predictions)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=lgbmmodel.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("SVM Confusion Matrix")
plt.show()





# print(accuracy)


joblib.dump(lgbmmodel, "Fitness_Trainer\models\lgbm_model.pth")

