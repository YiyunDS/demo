# 🤖 ML Demo - Impress Your Colleagues

A collection of impressive ML demos for NLP/ML scientists.

---

## 🎯 Quick Start

### Option 1: Real Data Demo (Recommended)
```bash
cd demo
python3 notebooks/demo_real_data_v2.py
```

**What it does:**
- Downloads real IMDB sentiment data from HuggingFace
- Trains TF-IDF + Logistic Regression model
- **86.4% validation accuracy**
- Creates confusion matrix visualization

**Output:** `assets/real_data_results.png`

---

### Option 2: Beautiful ASCII Visualizations (Works Instantly)
```bash
cd demo
python3 notebooks/demo_beautiful_visualizations.py
```

**What it does:**
- Beautiful ASCII charts and visualizations
- Shows complete ML pipeline
- No dependencies required

---

## 📁 Folder Structure

```
demo/
├── README.md                    # This file
├── notebooks/
│   ├── demo_real_data_v2.py    # ⭐ PRIMARY: Real data demo
│   └── demo_beautiful_visualizations.py  # Fallback: ASCII visuals
├── scripts/
│   └── (helper scripts)
└── assets/
    └── real_data_results.png   # Visualization output
```

---

## 📊 Demo 1: Real IMDB Sentiment Analysis

**Data Source:** HuggingFace Datasets (IMDB)

**Pipeline:**
1. 📥 Load 25,000 real movie reviews
2. 🔧 Preprocess (TF-IDF vectorization)
3. 🤖 Train Logistic Regression
4. 📈 Evaluate (86.4% accuracy)
5. 📊 Visualize (confusion matrix)

**Results:**
- Validation Accuracy: **86.4%**
- Confusion Matrix: 424 TN, 440 TP, 76 FP, 60 FN
- Dataset: Balanced 2,500 positive + 2,500 negative

---

## 📊 Demo 2: Beautiful Visualizations

**Features:**
- Model comparison charts
- Training progress curves
- Confusion matrix
- Error analysis
- Feature importance

---

## 🎬 Running the Demo

```bash
# Navigate to demo folder
cd ~/GitHub/demo

# Run real data demo (requires dependencies)
pip install datasets transformers torch sklearn matplotlib seaborn pandas numpy
python3 notebooks/demo_real_data_v2.py

# OR run ASCII visualization demo (no dependencies)
python3 notebooks/demo_beautiful_visualizations.py
```

---

## 🎯 Talking Points for ML Scientists

1. **"This isn't just text generation — it's a full ML pipeline"**
2. **"Real data from HuggingFace, downloaded live"**
3. **"End-to-end: data → features → models → evaluation"**
4. **"Proper ML rigor: train/val splits, confusion matrix, error analysis"**
5. **"Production-ready code structure"**

---

## 🛠️ Requirements

For real data demo:
```bash
pip install datasets transformers torch sklearn matplotlib seaborn pandas numpy
```

For ASCII demo: No requirements (uses only Python standard library)

---

## 📈 Expected Output (Real Data Demo)

```
📊 REAL DATA ANALYSIS - IMDB Sentiment
======================================================

⏰ Started: 16:45:40

📥 Loading IMDB Dataset from HuggingFace...
   ✓ Total training samples: 25,000
   ✓ Total test samples: 25,000

📊 Sampled Dataset:
   • Total: 5,000
   • Positive: 2,500
   • Negative: 2,500

📈 Results:
   • Validation Accuracy: 86.4%

✅ REAL DATA PIPELINE COMPLETE!
```

---

## 💡 Tips

- The real data demo is more impressive — shows actual ML execution
- The ASCII demo is a great fallback if dependencies fail
- Both demos show the same pipeline methodology
- Visualization files can be used in presentations

---

**Ready to impress!** 🚀

---
*Demo collection created: 2026-01-30*
