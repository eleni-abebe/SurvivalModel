import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

data=pd.read_csv('Titanic-Dataset.csv')
data.info()
print(data.isnull().sum())
#data cleaning and feature engineering

def preprocess_data(df):
        df.drop(columns= ['PassengerId','Name','Ticket','Cabin','Embarked' ] , inplace=True)
    
        fill_missing_ages(df)
        #convert gender from letter to int   1 or 0
        df['Sex']= df['Sex'].map({'male':1,"female":0})
        #feature engineering- create new columns in a data for better performance
        df['Familysize'] =df['SibSp']+df['Parch']
        
        df['Isalone']=np.where(df['Familysize']== 0, 1,0)
        df['Farebin']= pd.qcut(df['Fare'], 4, labels=False)
        df['AgeBin']=pd.cut(df['Age'],bins=[0,12,20,40,60, np.inf] , labels=False)
        return df
    
#fill missing ages
def fill_missing_ages(df):
    age_fill_map={}
    for pclass in df['Pclass'].unique():
        if pclass not in age_fill_map:
            age_fill_map[pclass]=df[df["Pclass"]==pclass]['Age'].median()
                
    df['Age']=df.apply(lambda row:age_fill_map[row['Pclass']] if pd.isnull(row['Age']) else row['Age'], axis=1)
    
data= preprocess_data(data)
#create features and target variable 
X=data.drop(columns=['Survived'])
y=data['Survived']

X = X.dropna()
y = y.loc[X.index]  # keep labels aligned

X_train ,X_test, y_train ,y_test= train_test_split(X , y , test_size=0.2, random_state=42)
# ml preprocessing
scaler =MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#model training but first hypertuning-get the best model
#knn
def tune_model(X_train, y_train):
    param_grid={
        "n_neighbors":range(1,21) ,
        "metric" :["euclidean" ,"manhattan", "minkowski"],
        "weights": ["uniform","distance"]
    }
    
    model=KNeighborsClassifier()
    grid_search = GridSearchCV(model,param_grid,cv=5 ,n_jobs=-1) #n_jobs=-1 → use all CPU cores for faster computation.
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_

best_model=tune_model( X_train,y_train)

#prediction and evaluate
def evaluate_model(model,X_test ,y_test):
    prediction = model.predict(X_test)
    accuracy=accuracy_score(y_test ,prediction)
    matrix=confusion_matrix(y_test ,prediction)
    return accuracy , matrix 
accuracy , matrix =evaluate_model(best_model ,X_test , y_test)

print(f'Accuracy: {accuracy *100: .2f}%  ') 
print ('confusion matrix')
print(matrix)


#plot
def plot_model(matrix):
    plt.figure(figsize=(10,7))
    sns.heatmap(matrix ,annot=True, fmt='d', xticklabels=['survived', 'not survived'], yticklabels=['not survived', 'survived'])
    
    plt.title('confusion matrix')
    plt.xlabel('predicted value')
    plt.ylabel('true value')
    plt.show()

plot_model(matrix)