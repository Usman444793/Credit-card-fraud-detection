from __future__ import print_function
from cProfile import label
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import joblib
import warnings
warnings.filterwarnings('ignore')
raw_data=pd.read_csv("creditcard.csv")
print(raw_data)
labels = raw_data.Class.unique()
sizes = raw_data.Class.value_counts().values
fig, ax  = plt.subplots()
ax.pie(sizes,labels=labels,autopct='%1.3f%%')
ax.set_title('Target Variable Value Counts')
plt.show()
correlation_value = raw_data.corr()['Class'].drop('Class')
correlation_value.plot(kind='barh',figsize=(10,6))
raw_data.iloc[:, 1:30] = StandardScaler().fit_transform(raw_data.iloc[:, 1:30])
X = raw_data.drop("Class", axis=1)
y = raw_data["Class"]
X = normalize(X, norm="l1")
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.3,random_state=42)
w_train = compute_sample_weight('balanced',y_train)
dt = DecisionTreeClassifier(max_depth=4,random_state=35)
dt.fit(X_train,y_train,sample_weight=w_train)
y_pred_dt = dt.predict_proba(X_test)[:,1]
roc_auc_dt = roc_auc_score(y_test, y_pred_dt)
print('Decision Tree ROC-AUC score : {0:.3f}'.format(roc_auc_dt))
svm = LinearSVC(class_weight='balanced',random_state=31,loss='hinge',fit_intercept=False)
svm.fit(X_train,y_train)
y_pred_svm = svm.decision_function(X_test)
roc_auc_svm = roc_auc_score(y_test, y_pred_svm)
print("SVM ROC-AUC score: {0:.3f}".format(roc_auc_svm))
y_pred = dt.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
from sklearn.model_selection import cross_val_score
scores = cross_val_score(dt, X, y, cv=5, scoring='roc_auc')
print(scores.mean())
joblib.dump(dt, "fraud_detection_model.pkl")