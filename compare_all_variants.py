import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

datasets = [
    ('Base.csv', 'Base'),
    ('Variant I.csv', 'Variant I'),
    ('Variant II.csv', 'Variant II'),
    ('Variant III.csv', 'Variant III'),
    ('Variant IV.csv', 'Variant IV'),
    ('Variant V.csv', 'Variant V')
]

results = []

for dataset_path, dataset_name in datasets:
    print(f"\nProcessing: {dataset_name}")

    try:
        df = pd.read_csv(dataset_path)
        print(f"  Loaded {len(df)} samples")

        X = df.drop(['fraud_bool'], axis=1)
        y = df['fraud_bool']

        for col in X.select_dtypes(include=['object']).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        results.append({
            'Dataset': dataset_name,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'TP': tp
        })

        print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    except FileNotFoundError:
        print(f"  File not found: {dataset_path}")
        continue
    except Exception as e:
        print(f"  Error: {str(e)}")
        continue

print("\n" + "="*60)
print("CONFUSION MATRIX RESULTS")
print("="*60)
print(f"{'Dataset':<15} {'TN':<10} {'FP':<10} {'FN':<10} {'TP':<10}")
print("-"*60)

for result in results:
    print(f"{result['Dataset']:<15} {result['TN']:<10} {result['FP']:<10} {result['FN']:<10} {result['TP']:<10}")

df_results = pd.DataFrame(results)
df_results.to_csv('confusion_matrix_results.csv', index=False)
print("\nSaved: confusion_matrix_results.csv")
