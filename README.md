# Maternal Health Risk Prediction (`main.py`)

Script Python di Machine Learning per l'analisi esplorativa, il preprocessing e la classificazione del livello di rischio per la salute materna a partire dal dataset `Maternal Health Risk Data Set.csv`.

## Panoramica

Il flusso di lavoro implementato in `main.py` comprende:
1. **Caricamento e ispezione dei dati**: stampa di `info()`, statistiche descrittive, forma del dataset, tipi di dato e controllo di valori nulli/mancanti.
2. **Preprocessing**: codifica della variabile target `RiskLevel` tramite `LabelEncoder`, separazione delle feature (`X`) e divisione in training/test set (`80%` / `20%` con `train_test_split`).
3. **Visualizzazione esplorativa (EDA)**:
   - Countplot di `RiskLevel`
   - Heatmap della matrice di correlazione
   - Grafici di distribuzione per le feature numeriche (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`)
4. **Standardizzazione**: `StandardScaler` adattato su `X_train` e applicato a `X_test`.
5. **Ottimizzazione e modelli base (`GridSearchCV`, `cv=5`)**:
   - **K-NN** (`KNeighborsClassifier(weights='distance')`)
   - **Softmax Reg.** (`LogisticRegression(solver='saga', class_weight='balanced', max_iter=1000)`)
   - **SVC** (`SVC(class_weight='balanced')`)
   - **DT** (`DecisionTreeClassifier(class_weight='balanced')`)
   - **Naive-Bayes** (`GaussianNB()`)
6. **Ensemble**: `StackingClassifier` con meta-modello `LogisticRegression()`, validato con `cross_validate` (`f1_weighted` e `accuracy`).
7. **Valutazione finale**: `classification_report` e metriche pesate (`accuracy`, `precision`, `recall`, `f1_score`) sul test set.

## Requisiti

- Python 3.x
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`

Installazione rapida:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
