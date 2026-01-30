#!/usr/bin/env python3
"""
Real Data Demo: IMDB Sentiment Analysis (FINAL FIX)
==================================================
Using actual data from HuggingFace Datasets.

Usage:
    python3 demo_real_data_v2.py
"""

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import random

print("=" * 70)
print("📊 REAL DATA ANALYSIS - IMDB Sentiment")
print("=" * 70)
print(f"\n⏰ Started: {datetime.now().strftime('%H:%M:%S')}")

# Load real data - use correct splits
print("\n📥 Loading IMDB Dataset from HuggingFace...")
dataset = load_dataset("imdb")

# Get all labeled data
all_train = dataset['train']
all_test = dataset['test']

print(f"   ✓ Total training samples: {len(all_train):,}")
print(f"   ✓ Total test samples: {len(all_test):,}")

# Get positive and negative samples separately
positive_texts = [item['text'] for item in all_train if item['label'] == 1]
negative_texts = [item['text'] for item in all_train if item['label'] == 0]

print(f"\n📊 Dataset Statistics (Training):")
print(f"   • Positive reviews: {len(positive_texts):,}")
print(f"   • Negative reviews: {len(negative_texts):,}")

# Sample 2500 from each class for balanced dataset
random.seed(42)
pos_sample = random.sample(positive_texts, min(2500, len(positive_texts)))
neg_sample = random.sample(negative_texts, min(2500, len(negative_texts)))

# Combine and create labels
texts = pos_sample + neg_sample
labels = [1] * len(pos_sample) + [0] * len(neg_sample)

print(f"\n📊 Sampled Dataset:")
print(f"   • Total: {len(texts):,}")
print(f"   • Positive: {labels.count(1):,}")
print(f"   • Negative: {labels.count(0):,}")

# Convert to numpy
y = np.array(labels)

# Split
X_train, X_val, y_train, y_val = train_test_split(
    texts, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n🔧 Preprocessing...")
print(f"   • Training set: {len(X_train):,}")
print(f"   • Validation set: {len(X_val):,}")
print(f"   • Train positive: {int(np.sum(y_train == 1)):,}")
print(f"   • Train negative: {int(np.sum(y_train == 0)):,}")

# TF-IDF
print("\n📝 Creating TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
print(f"   ✓ Feature matrix: {X_train_tfidf.shape}")

# Train model
print("\n🤖 Training TF-IDF + Logistic Regression...")
model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_val_tfidf)
acc = accuracy_score(y_val, y_pred)
print(f"\n📈 Results:")
print(f"   • Validation Accuracy: {acc:.1%}")

# Confusion matrix
cm = confusion_matrix(y_val, y_pred)
print(f"\n📊 Confusion Matrix:")
print(f"   True Negatives:  {cm[0,0]}")
print(f"   False Positives: {cm[0,1]}")
print(f"   False Negatives: {cm[1,0]}")
print(f"   True Positives:  {cm[1,1]}")

# Create visualization
print("\n📊 Creating visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
            annot_kws={'size': 14})
axes[0].set_title('Confusion Matrix\n(Validation Set)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Predicted', fontsize=11)
axes[0].set_ylabel('Actual', fontsize=11)

# Accuracy bar
models = ['TF-IDF + LR\n(Baseline)']
accuracies = [acc * 100]
colors = ['#2E86AB']
bars = axes[1].bar(models, accuracies, color=colors, edgecolor='white', linewidth=2)
axes[1].set_ylabel('Accuracy (%)', fontsize=11)
axes[1].set_title('Model Performance', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 100)
for bar, acc_val in zip(bars, accuracies):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                 f'{acc_val:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

plt.tight_layout()
output_file = 'real_data_results.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
print(f"   ✅ Saved: {output_file}")

# Sample predictions
print("\n🎯 Sample Predictions:")
sample_texts = [
    "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged.",
    "Terrible waste of time. The plot was predictable and the acting was wooden.",
    "It was okay, not great but not terrible either. Some parts were good, some boring.",
]

sample_tfidf = vectorizer.transform(sample_texts)
sample_probs = model.predict_proba(sample_tfidf)

for text, probs in zip(sample_texts, sample_probs):
    pred = "Positive" if probs[1] > 0.5 else "Negative"
    conf = max(probs) * 100
    print(f'   • "{text[:50]}..."')
    print(f"     → {pred} ({conf:.0f}% confidence)")

print("\n" + "=" * 70)
print("✅ REAL DATA PIPELINE COMPLETE!")
print("=" * 70)
print(f"\n🎯 Validation Accuracy: {acc:.1%}")
print(f"📁 Visualization saved to: {output_file}")
print(f"📊 Dataset: IMDB (balanced 2,500 positive + 2,500 negative)")
print("\n🚀 Ready for Monday demo!")
print("=" * 70)
