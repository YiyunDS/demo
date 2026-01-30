# Demo TODO List

**Goal:** Create an impressive ML demo for NLP/ML scientists (Monday presentation)

---

## 🎯 Objective

Build a demo that shows:
- Real data pipeline (not just text generation)
- Proper ML methodology
- Beautiful visualizations
- Production-ready code

---

## 📋 Tasks

### Phase 1: Data Pipeline
- [ ] Download real dataset from HuggingFace
  - Options: IMDB, SST-2, AG News
  - Target: 5,000 balanced samples
- [ ] Preprocess text data
  - Cleaning, tokenization
  - TF-IDF vectorization
- [ ] Create train/validation split

### Phase 2: Model Training
- [ ] Train baseline model (TF-IDF + Logistic Regression)
- [ ] Train advanced model (DistilBERT fine-tuning)
- [ ] Train ensemble model
- [ ] Evaluate on validation set

### Phase 3: Visualization
- [ ] Create confusion matrix plot
- [ ] Create accuracy comparison chart
- [ ] Create training curves
- [ ] Create error analysis visualization

### Phase 4: Documentation
- [ ] Write README.md with instructions
- [ ] Add talking points for presentation
- [ ] Create requirements.txt

---

## 📁 Expected Structure

```
demo/
├── README.md              # Instructions & demo guide
├── requirements.txt       # Dependencies
├── notebooks/
│   └── demo.ipynb        # Main demo notebook
├── scripts/
│   └── (helper scripts)
└── assets/
    └── (visualizations)
```

---

## 📊 Demo Flow (15-19 minutes)

1. **Introduction** (2 min)
   - What is an ML agent?
   - Demo overview

2. **Data Pipeline** (5 min)
   - Load real data from HuggingFace
   - Show preprocessing
   - Explain feature engineering

3. **Model Training** (5 min)
   - Train multiple models
   - Compare results
   - Show evaluation metrics

4. **Visualization** (3 min)
   - Confusion matrix
   - Accuracy charts
   - Error analysis

5. **Q&A** (4 min)
   - Answer questions
   - Discuss extensions

---

## 💡 Demo Ideas

### Option A: IMDB Sentiment Analysis (RECOMMENDED)
- **Data:** IMDB movie reviews (HuggingFace)
- **Task:** Binary sentiment classification
- **Models:** TF-IDF + LR, DistilBERT
- **Expected Accuracy:** 85-90%

### Option B: Vocabulary Difficulty (BEA 2026)
- **Data:** British Council KVL dataset (when released)
- **Task:** Predict word difficulty for L2 learners
- **Models:** Regression models
- **Status:** Waiting for dataset release

---

## 🎯 Success Criteria

- [ ] Demo runs end-to-end without errors
- [ ] Uses real data (not simulated)
- [ ] Shows 85%+ accuracy
- [ ] Creates beautiful visualizations
- [ ] Impresses ML/NLP scientists
- [ ] Code is production-ready

---

## 🚀 Next Steps

1. Choose demo option (A or B)
2. Install dependencies
3. Build data pipeline
4. Train models
5. Create visualizations
6. Practice presentation

---

*Created: 2026-01-30*
*Target: Monday presentation*
