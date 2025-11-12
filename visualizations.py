import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Read confusion matrix results
df = pd.read_csv('confusion_matrix_results.csv')

# Calculate metrics to find the best model
df['Accuracy'] = (df['TP'] + df['TN']) / (df['TP'] + df['TN'] + df['FP'] + df['FN'])
df['Precision'] = df['TP'] / (df['TP'] + df['FP'])
df['Recall'] = df['TP'] / (df['TP'] + df['FN'])
df['F1_Score'] = 2 * (df['Precision'] * df['Recall']) / (df['Precision'] + df['Recall'])

# Select best model based on F1 Score (balances precision and recall)
best_idx = df['F1_Score'].idxmax()
best_model = df.iloc[best_idx]

# Create confusion matrix from best model
cm = np.array([[best_model['TN'], best_model['FP']],
               [best_model['FN'], best_model['TP']]])

print(f"\nBest Model: {best_model['Dataset']}")
print(f"Accuracy: {best_model['Accuracy']:.4f}")
print(f"Precision: {best_model['Precision']:.4f}")
print(f"Recall: {best_model['Recall']:.4f}")
print(f"F1 Score: {best_model['F1_Score']:.4f}\n")

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Predicted\nNon-Fraud', 'Predicted\nFraud'],
            yticklabels=['Actual\nNon-Fraud', 'Actual\nFraud'],
            annot_kws={"size": 16, "weight": "bold"})

plt.title(f'Confusion Matrix\nFraud Detection Model - {best_model["Dataset"]} (Best Performer)',
          fontsize=16, fontweight='bold', pad=20)
plt.ylabel('Actual Class', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')

plt.text(0.5, 0.25, 'TN', ha='center', va='center', fontsize=12, color='white', fontweight='bold')
plt.text(1.5, 0.25, 'FP', ha='center', va='center', fontsize=12, color='white', fontweight='bold')
plt.text(0.5, 1.25, 'FN', ha='center', va='center', fontsize=12, color='black', fontweight='bold')
plt.text(1.5, 1.25, 'TP', ha='center', va='center', fontsize=12, color='black', fontweight='bold')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrix.png")
plt.close()
