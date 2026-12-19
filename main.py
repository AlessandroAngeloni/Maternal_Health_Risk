import numpy as np
import pandas as pd
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score,precision_score, recall_score, f1_score

pd.set_option('display.expand_frame_repr', False)
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

if __name__ == '__main__':

    df = pd.read_csv('Maternal Health Risk Data Set.csv', delimiter=',')

    print(df.info())
    print(df.describe().T.to_string())

    print('Shape: ', df.shape)
    print('Types:\n', df.dtypes)
    print('Missing Value: ', df.notna().values.any())
    print('\nNull elements: ', df.isnull().values.any())

    # Definizione della variabile target e discretizzazione
    y = df['RiskLevel']

    lenc= LabelEncoder()
    y = lenc.fit_transform(y)
    lenc_name_mapping = dict(zip(lenc.transform(lenc.classes_), lenc.classes_))
    print('\nTarget Variable Discretization: \n', lenc_name_mapping)
    target_names = [lenc_name_mapping[x] for x in lenc_name_mapping]

    # Definizione della design matrix
    X = df.drop(['RiskLevel'], axis=1)

    # Grafico numero RiskLevel
    sns.countplot(x="RiskLevel", data=df)
    df.loc[:, "RiskLevel"].value_counts()
    plt.show()

    # Matrice di correlazione
    temp_df = pd.concat([X, pd.DataFrame(y, columns=["Risklevel"])], axis=1, sort=False)  # dataframe temporaneo per visualizzazione
    plt.figure(figsize=(12, 10), dpi=80)
    sns.heatmap(
        temp_df.corr(),
        xticklabels=temp_df.corr().columns,
        yticklabels=temp_df.corr().columns,
        center=0,
        annot=True,
        fmt='.2f',
        square=True,
        linewidths=.5)
    plt.show()

    # Grafici delle distribuzioni
    def distplot(feature, frame, color='g'):
        plt.figure(figsize=(8, 4))
        plt.title("Distribution for {}".format(feature))
        ax = sns.distplot(frame[feature], color='b')
        plt.show()

    numerical_cols=['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']

    for feat in numerical_cols:
        distplot(feat, X)


    # Splitting: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Scaling
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)

    # Modelli
    models = [KNeighborsClassifier(weights='distance'),
              LogisticRegression(solver='saga', class_weight='balanced', max_iter=1000),
              SVC(class_weight='balanced'),
              DecisionTreeClassifier(class_weight='balanced'),
              GaussianNB()]

    models_names = ['K-NN',
                    'Softmax Reg.',
                    'SVC',
                    'DT',
                    'Naive-Bayes']

    models_hparameters = [{'n_neighbors': list(range(1, 10, 2))},  # KNN
                         {'l1_ratio': [0.0, 0.5, 1.0], 'C': [1e-5, 5e-5, 1e-4, 5e-4, 1]},
                         {'C': [1e-5, 1e-2, 1, 1e1, 1e2], 'kernel': ['rbf'], 'gamma': [0.001, 0.0001]},  # SVM
                         {'criterion': ['gini', 'entropy']},  # DT
                         {} # il modello Naive-Bayes non ha parametri da ottimizzare
                         ]

    chosen_hparameters = []
    estimators = []

    for model, model_name, hparameters in zip(models, models_names, models_hparameters):
        print('\n ', model_name)
        clf = GridSearchCV(estimator=model, param_grid=hparameters, scoring='accuracy', cv=5)
        clf.fit(X_train, y_train)
        chosen_hparameters.append(clf.best_params_)
        estimators.append((model_name, clf))
        print('Accuracy:  ', clf.best_score_)

    print('\n--- Ensemble e Cross Validation ---')

    clf_stack = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    scores = cross_validate(clf_stack, X_train, y_train, cv=5, scoring=('f1_weighted', 'accuracy'))
    print('The cross-validated weighted F1-score of the Stacking Ensemble is ', np.mean(scores['test_f1_weighted']))
    print('The cross-validated Accuracy of the Stacking Ensemble is ', np.mean(scores['test_accuracy']))
    final_model = clf_stack


    # Training Finale
    final_model.fit(X_train, y_train)

    # Fase di Testing
    X_test = scaler.transform(X_test)

    y_pred = final_model.predict(X_test)

    # Risultati finali
    print('\n---- Risultati Finali -----')
    print("\nClassification Report:\n", metrics.classification_report(y_test, y_pred))

    print('\n---- Risultati Testing Finale -----')
    print('Accuracy is ', accuracy_score(y_test, y_pred))
    print('Precision is ', precision_score(y_test, y_pred, average='weighted'))
    print('Recall is ', recall_score(y_test, y_pred, average='weighted'))
    print('F1-Score is: ', f1_score(y_test, y_pred, average='weighted'))