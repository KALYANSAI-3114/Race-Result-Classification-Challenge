# 🏆 Formula 1 Race Result Prediction Model

**🎯 Hackathon**: [Synapse: The Kaggle Competition](https://unstop.com/hackathons/synapse-the-kaggle-competition-ascent-scaler-school-of-technology-bengaluru-karnataka-1669636)

**🚀 Competition**: [Formula 1 Race Result Classification Challenge](https://www.kaggle.com/competitions/formula-1-race-result-classification-challenge)

A production-ready machine learning pipeline for predicting Formula 1 driver finishing positions using advanced ensemble methods and feature engineering.

## 📋 Overview

This project implements a comprehensive ML system to predict F1 race finishing positions based on historical race data, driver performance metrics, constructor information, and circuit characteristics. Submitted for **Synapse: The Kaggle Competition** hackathon.

**Model Architecture**: Weighted ensemble combining XGBoost, LightGBM, CatBoost, and Random Forest

**Best Performance**: 
- MAE: 4.62 positions
- RMSE: 5.66
- R² Score: 0.4464 (44.64% variance explained)

---

## 📊 Dataset

### Training Data
- **File**: `train.csv`
- **Samples**: 25,749 records
- **Features**: 28 columns (after preprocessing)

### Test Data
- **File**: `test.csv`
- **Samples**: 919 records
- **Features**: 27 columns (no target variable)

### Features Include
- **Race Information**: Year, round, circuit ID, coordinates
- **Driver Data**: Age, nationality, career wins, previous championship points
- **Constructor Data**: Constructor ID, previous points
- **Qualifying Metrics**: Q1, Q2, Q3 times, best qualifying time
- **Race Dynamics**: Grid position, pit stop data, rolling average position
- **Circuit Details**: Track length, number of turns, altitude

---

## 🏅 Competition Details

### Hackathon Information
- **Event**: Synapse: The Kaggle Competition
- **Platform**: Kaggle
- **Competition Link**: [Formula 1 Race Result Classification Challenge](https://www.kaggle.com/competitions/formula-1-race-result-classification-challenge)
- **Challenge Type**: Regression - Predicting F1 driver finishing positions
- **Evaluation Metric**: Mean Absolute Error (MAE)

### Submission Requirements
- **Format**: CSV file with columns: `id`, `finishing_position`
- **Predictions**: Integer values representing race finishing positions (1-20)
- **File**: `submission.csv`
- **Deadline**: As per Kaggle competition timeline

### Competition Objectives
✅ Predict accurate F1 race finishing positions  
✅ Minimize prediction error (MAE)  
✅ Achieve highest accuracy among competitors  
✅ Demonstrate advanced ML and feature engineering techniques  

---

## 🔧 Setup & Installation

### Prerequisites
- Python 3.11+
- pip or conda

### Installation

1. **Clone/Download the project**
```bash
cd d:\Synapse
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Dependencies
- `numpy` - Numerical computing
- `pandas` - Data manipulation
- `scikit-learn` - ML utilities and preprocessing
- `xgboost` - XGBoost model
- `lightgbm` - LightGBM model
- `catboost` - CatBoost model
- `matplotlib` - Visualization
- `seaborn` - Statistical visualization
- `scipy` - Statistical functions

---

## 📁 Project Structure

```
d:\Synapse/
├── README.md                    # This file
├── .gitignore                   # Git ignore rules
├── requirements.txt             # Python dependencies
├── training_model.ipynb         # Main ML pipeline notebook
├── train.csv                    # Training data
├── test.csv                     # Test data
├── submission.csv               # Model predictions
├── sample_submission.csv        # Example submission format
└── venv/                        # Virtual environment (ignored)
```

---

## 🚀 Usage

### Running the Pipeline

1. **Activate virtual environment**
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

2. **Open Jupyter Notebook**
```bash
jupyter notebook training_model.ipynb
```

3. **Execute cells in order**
   - Each section builds on previous ones
   - Cells are organized by functionality:
     - Data Loading & Exploration
     - Data Cleaning & Preprocessing
     - Feature Engineering
     - Model Training & Evaluation
     - Predictions & Submission

### Output Files
- **submission.csv** - Contains predictions (id, finishing_position)
- **Visualizations** - Feature importance plots, error analysis, model comparison

### Quick Start - Generate Submission

```bash
# 1. Activate virtual environment
venv\Scripts\activate

# 2. Run notebook cells (in Jupyter)
jupyter notebook training_model.ipynb

# 3. Run all cells from top to bottom
# The notebook will automatically generate submission.csv

# 4. Submit to Kaggle
# Go to: https://www.kaggle.com/competitions/formula-1-race-result-classification-challenge
# Upload the submission.csv file
```

**That's it!** The `submission.csv` file will be ready for Kaggle submission after running all notebook cells.

---

## 📈 Pipeline Components

### 1. Data Cleaning
- Missing value imputation (median strategy for numerical, intelligent fill for qualifications)
- Duplicate detection and removal
- Categorical encoding for driver/constructor nationalities
- Result: **0 missing values** in final dataset

### 2. Feature Engineering
**36 engineered features** from original 22:

**Domain-Specific Features**:
- `qual_rank_advantage` - Qualifying performance ratio
- `grid_minus_avg` - Grid position advantage
- `constructor_driver_strength` - Combined team power
- `pit_stop_efficiency` - Pit stop optimization
- `age_penalty` - Performance curve vs optimal age (28)
- `experience_score` - Career achievement metric
- `circuit_difficulty` - Track complexity (length × turns)

**Statistical Features**:
- Z-score outlier detection
- Polynomial features for non-linearity
- Correlation-based feature selection

### 3. Model Training
Four ensemble models trained with optimized hyperparameters:

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| XGBoost | 4.6282 | 5.6703 | 0.4440 |
| LightGBM | 4.6290 | 5.6996 | 0.4383 |
| CatBoost | 4.6307 | 5.6530 | 0.4474 |
| Random Forest | 4.6553 | 5.7259 | 0.4331 |
| **Ensemble** | **4.6184** | **5.6584** | **0.4464** |

### 4. Ensemble Weighting
Weighted average based on inverse MAE:
- XGBoost: 25.04%
- LightGBM: 25.04%
- CatBoost: 25.03%
- Random Forest: 24.89%

### 5. Cross-Validation
5-Fold CV for robustness verification:
- XGBoost CV MAE: 4.7897 ± 0.0457
- LightGBM CV MAE: 4.7641 ± 0.0524

### 6. Error Analysis
- Mean Absolute Error: 4.62 positions
- % predictions within 1 position: 12.60%
- % predictions within 2 positions: 24.78%
- % predictions within 3 positions: 37.24%

---

## 🎯 Key Features

✅ **Production-Ready**
- Comprehensive error handling
- Data validation at each step
- Quality assurance checks
- Realistic prediction constraints (1-20 for F1 grid)

✅ **Interpretability**
- Feature importance analysis
- Residual analysis plots
- Model comparison visualizations
- Cross-validation metrics

✅ **Scalability**
- Efficient preprocessing pipeline
- Multi-model ensemble approach
- Parallel processing support
- Optimized hyperparameters

✅ **Best Practices**
- Multicollinearity detection and removal
- Stratified data handling
- Standardized scaling with RobustScaler
- Random seed for reproducibility

---

## 📊 Model Performance Insights

### Top Predictive Features (by importance)
1. **qual_rank_advantage** (35% importance) - Qualifying performance
2. **grid** - Starting grid position
3. **grid_zscore** - Grid position outliers
4. **prev_constructor_points** - Team strength
5. **rolling_avg_position** - Historical consistency

### Validation Results
- **Training samples**: 20,599
- **Validation samples**: 5,150
- **Test samples**: 919
- **Feature count**: 36 (after engineering)

### Error Distribution
- Mean residual: 0.1025 (nearly unbiased)
- Residual std dev: 5.6581
- 95th percentile error: 10.69 positions

---

## 🔍 Hyperparameter Tuning

### XGBoost Configuration
```python
n_estimators=1500, learning_rate=0.02, max_depth=9,
min_child_weight=2, subsample=0.85, colsample_bytree=0.85,
gamma=0.15, reg_alpha=1.0, reg_lambda=2.0
```

### LightGBM Configuration
```python
n_estimators=800, learning_rate=0.02, max_depth=10,
num_leaves=50, min_child_samples=10, subsample=0.9,
colsample_bytree=0.9, reg_alpha=0.5, reg_lambda=1.0
```

### CatBoost Configuration
```python
iterations=800, learning_rate=0.02, depth=9,
l2_leaf_reg=5, subsample=0.9
```

### Random Forest Configuration
```python
n_estimators=200, max_depth=20, min_samples_split=5,
min_samples_leaf=2
```

---

## 📝 Submission Format

The submission file (`submission.csv`) contains:
- **Column 1**: `id` - Test record identifier
- **Column 2**: `finishing_position` - Predicted race finishing position (1-20)

**Example**:
```
id,finishing_position
1098_846,10
1098_857,15
1098_848,13
```

---

## 🔄 Reproducibility

The pipeline is fully reproducible:
- Random seeds set to 42 for all models
- Train-test split ratio: 80-20
- Consistent preprocessing and feature engineering
- Fixed hyperparameters across all runs

---

## 📚 Libraries & Versions

See `requirements.txt` for complete dependency list.

Key libraries:
- numpy >= 2.0
- pandas >= 3.0
- scikit-learn >= 1.8
- xgboost >= 3.2
- lightgbm >= 4.6
- catboost >= 1.0
- matplotlib >= 3.10
- seaborn >= 0.13
- scipy >= 1.17

---

## 🛠️ Troubleshooting

### Memory Issues
If training fails due to memory:
- Reduce `n_estimators` for ensemble models
- Decrease `num_leaves` in LightGBM
- Reduce number of features

### Slow Training
- Ensure `n_jobs=-1` is set for parallel processing
- Verify virtual environment is using all cores
- Check system resource availability

### Missing Dependencies
```bash
pip install -r requirements.txt --upgrade
```

---

## 👨‍💼 Model Development Approach

This project follows **enterprise ML practices**:
1. **Exploratory Data Analysis** - Understand data distributions
2. **Data Cleaning** - Handle missing values strategically
3. **Feature Engineering** - Domain-driven feature creation
4. **Multicollinearity Analysis** - Remove redundant features
5. **Model Selection** - Multiple algorithms for comparison
6. **Hyperparameter Tuning** - Optimize each model
7. **Ensemble Methods** - Combine strengths of multiple models
8. **Cross-Validation** - Verify generalization
9. **Error Analysis** - Understand prediction failures
10. **Production Deployment** - Generate final predictions

---

## 📞 Support

For issues or improvements:
1. Check the notebook comments for detailed explanations
2. Review error messages in detail
3. Verify data file formats match expected structure
4. Ensure all dependencies are installed correctly

---

## 🎯 Hackathon Submission Checklist

Before submitting to **Synapse: The Kaggle Competition**, ensure:

- ✅ `submission.csv` file is generated and contains all 919 predictions
- ✅ File format is correct: columns are `id` and `finishing_position`
- ✅ All predictions are integers between 1 and 20
- ✅ No missing values in the submission file
- ✅ File size is reasonable (~11-12 KB)
- ✅ You're logged in to [Kaggle](https://www.kaggle.com)
- ✅ Navigate to [Formula 1 Race Result Classification Challenge](https://www.kaggle.com/competitions/formula-1-race-result-classification-challenge)
- ✅ Click "Submit Predictions" and upload `submission.csv`

### Performance Targets
- **Expected MAE**: 4.6 - 4.8 positions
- **Expected R² Score**: 0.43 - 0.45
- **Competitive Rank**: Top 20% of leaderboard

### Future Improvements
- Fine-tune hyperparameters further
- Test additional ensemble methods
- Implement stacking/blending techniques
- Use advanced feature selection algorithms
- Incorporate external race data sources
- Apply neural network models (LSTM/GRU for sequence data)

---

## 📄 License

This project is provided as-is for educational and professional use.

---

## 🙏 Acknowledgments

Built with:
- XGBoost, LightGBM, CatBoost ensemble models
- Scikit-learn preprocessing and validation
- Pandas for data manipulation
- Professional ML best practices

---

**Last Updated**: April 2026  
**Model Version**: 1.0 Production  
**Status**: ✅ Ready for Kaggle Submission  
**Hackathon**: Synapse: The Kaggle Competition  
**Competition**: [Formula 1 Race Result Classification Challenge](https://www.kaggle.com/competitions/formula-1-race-result-classification-challenge)
