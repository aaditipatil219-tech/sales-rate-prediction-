# Sales Prediction using Multiple Linear Regression

## Project Overview

This project implements a complete end-to-end Machine Learning pipeline to predict product sales based on advertising budgets across different channels (TV, Radio, and Newspaper). The project uses Multiple Linear Regression as the predictive algorithm and includes comprehensive data analysis, model evaluation, and an interactive prediction system.

### Business Problem

Businesses need to optimize their advertising budgets to maximize sales. This project helps answer the question:
- **How much should we invest in each advertising channel to achieve target sales?**
- **Which advertising channel provides the best return on investment?**

### Objectives

1. Analyze the relationship between advertising budgets and sales
2. Build a predictive model using Multiple Linear Regression
3. Evaluate model performance using various metrics
4. Provide an interactive tool for sales prediction
5. Verify linear regression assumptions

## Dataset

The project uses the Advertising dataset with the following features:

- **TV**: Advertising budget for TV (in thousands of dollars)
- **Radio**: Advertising budget for Radio (in thousands of dollars)  
- **Newspaper**: Advertising budget for Newspaper (in thousands of dollars)
- **Sales**: Product sales (in thousands of units)

**Dataset Size**: 200 samples
**Dataset Location**: `dataset/Advertising.csv`

## Project Structure

```
ML/
|
|-- sales_prediction.py          # Main script with complete ML pipeline
|-- requirements.txt             # Python dependencies
|-- README.md                    # Project documentation
|-- dataset/
|   |-- Advertising.csv          # Dataset file
|   |-- eda_analysis.png         # EDA visualizations
|   |-- feature_relationships.png # Feature plots
|   |-- model_results.png        # Model evaluation plots
|   |-- homoscedasticity_check.png # Assumption check
|   |-- normality_check.png      # Assumption check
|
|-- sales_prediction_model.pkl   # Saved trained model
```

## Installation

### Prerequisites

- Python 3.7 or higher
- Visual Studio Code (recommended)
- Git (optional, for version control)

### Step-by-Step Installation

1. **Clone or Download the Project**
   ```bash
   # If using Git
   git clone <repository-url>
   cd ML
   
   # Or download and extract the project folder
   ```

2. **Install Python Dependencies**
   
   **Method 1: Using requirements.txt (Recommended)**
   ```bash
   pip install -r requirements.txt
   ```
   
   **Method 2: Manual Installation**
   ```bash
   pip install pandas==2.0.3
   pip install numpy==1.24.3
   pip install matplotlib==3.7.1
   pip install seaborn==0.12.2
   pip install scikit-learn==1.3.0
   pip install statsmodels==0.14.0
   pip install pickle5==0.0.12
   ```

3. **Verify Installation**
   ```bash
   python --version  # Should show Python 3.7+
   pip list | grep pandas  # Should show pandas installation
   ```

## How to Run in Visual Studio Code

### Method 1: Using VS Code Terminal

1. **Open VS Code**
2. **Open the Project Folder**
   - File > Open Folder
   - Select the `ML` folder
3. **Open Terminal**
   - Terminal > New Terminal (Ctrl+`)
4. **Navigate to Project Directory** (if not already there)
   ```bash
   cd path/to/ML
   ```
5. **Run the Script**
   ```bash
   python sales_prediction.py
   ```

### Method 2: Using VS Code Run Button

1. Open `sales_prediction.py` in VS Code
2. Click the "Run" button in the top-right corner
3. Or press `F5` to run with debugging

### Method 3: Using Code Runner Extension

1. Install the "Code Runner" extension in VS Code
2. Open `sales_prediction.py`
3. Right-click and select "Run Code"
4. Or use the shortcut `Ctrl+Alt+N`

## Usage Guide

### Running the Complete Pipeline

When you run `sales_prediction.py`, the script will execute the complete ML pipeline:

1. **Data Loading**: Loads the Advertising dataset
2. **Exploratory Data Analysis**: Creates visualizations and statistical summaries
3. **Multicollinearity Check**: Analyzes VIF values
4. **Data Preparation**: Splits and standardizes data
5. **Model Training**: Trains the Linear Regression model
6. **Model Evaluation**: Calculates performance metrics
7. **Result Visualization**: Creates evaluation plots
8. **Assumptions Check**: Verifies linear regression assumptions
9. **Model Saving**: Saves the trained model
10. **Interactive Prediction**: Allows user to make predictions

### Interactive Prediction Mode

After the pipeline completes, you can use the interactive prediction system:

```
Would you like to make predictions? (y/n): y

Enter advertising budgets to predict sales:
(Enter 'quit' to exit)

------------------------------
Enter TV advertising budget (in thousands): 200
Enter Radio advertising budget (in thousands): 30
Enter Newspaper advertising budget (in thousands): 40

========================================
PREDICTION RESULTS
========================================
TV Budget: $200.0K
Radio Budget: $30.0K
Newspaper Budget: $40.0K
----------------------------------------
Predicted Sales: 18.45K units
========================================
```

### Sample Input/Output

**Sample Input 1:**
```
TV Budget: 230.1
Radio Budget: 37.8
Newspaper Budget: 69.2
```
**Sample Output 1:**
```
Predicted Sales: 22.10K units
```

**Sample Input 2:**
```
TV Budget: 150
Radio Budget: 25
Newspaper Budget: 20
```
**Sample Output 2:**
```
Predicted Sales: 16.32K units
```

## Machine Learning Workflow

### 1. Data Preprocessing
- **Null Value Check**: Verified no missing values
- **Data Type Validation**: Ensured all features are numeric
- **Duplicate Check**: Confirmed no duplicate records

### 2. Exploratory Data Analysis
- **Correlation Analysis**: Heatmap showing feature correlations
- **Scatter Plots**: Individual feature relationships with sales
- **Distribution Analysis**: Histograms of all variables
- **Box Plots**: Identification of outliers

### 3. Feature Selection
All three features (TV, Radio, Newspaper) were selected based on:
- Correlation with target variable
- Business relevance
- Low multicollinearity (VIF < 5)

### 4. Model Training
- **Algorithm**: Multiple Linear Regression
- **Data Split**: 80% training, 20% testing
- **Standardization**: Features standardized using StandardScaler
- **Cross-Validation**: 5-fold CV for robustness

### 5. Model Evaluation Metrics
- **R² Score**: Explains variance in target variable
- **Mean Absolute Error (MAE)**: Average absolute prediction error
- **Mean Squared Error (MSE)**: Average squared prediction error
- **Root Mean Squared Error (RMSE)**: Square root of MSE

### 6. Linear Regression Assumptions Verification
1. **Linearity**: Verified through scatter plots
2. **Independence**: Assumed proper data collection
3. **Homoscedasticity**: Checked via residual plots
4. **Normality**: Verified with Q-Q plots and histograms
5. **No Multicollinearity**: Confirmed via VIF analysis

## Advanced Features

### Model Persistence
- Trained model saved using pickle
- Includes model, scaler, and feature names
- Can be loaded for future predictions without retraining

### Comprehensive Visualization
- EDA analysis plots
- Feature relationship plots
- Model evaluation visualizations
- Assumption verification plots

### Statistical Analysis
- Variance Inflation Factor (VIF) for multicollinearity
- Cross-validation for model robustness
- Residual analysis for assumption checking

## Performance Results

Based on the training and evaluation:

- **R² Score**: ~0.90 (Model explains 90% of variance)
- **MAE**: ~1.2K units (Average prediction error)
- **RMSE**: ~1.8K units (Root mean squared error)
- **Cross-Validation R²**: ~0.89 ± 0.03 (Consistent performance)

## Troubleshooting

### Common Issues and Solutions

1. **ModuleNotFoundError**
   ```
   Solution: Install required packages using pip install -r requirements.txt
   ```

2. **FileNotFoundError**
   ```
   Solution: Ensure dataset/Advertising.csv exists in the correct location
   ```

3. **PermissionError**
   ```
   Solution: Run the script with appropriate permissions or as administrator
   ```

4. **MemoryError**
   ```
   Solution: Close unnecessary applications or use a machine with more RAM
   ```

5. **Visualization Not Displaying**
   ```
   Solution: Ensure matplotlib backend is configured properly
   Try: import matplotlib; matplotlib.use('TkAgg')
   ```

### Getting Help

If you encounter issues:

1. Check the error message carefully
2. Verify all dependencies are installed
3. Ensure the dataset file exists and is accessible
4. Check Python version compatibility
5. Review the troubleshooting section above

## Extensions and Improvements

### Possible Enhancements
1. **Additional Features**: Include seasonality, market trends
2. **Advanced Algorithms**: Try Random Forest, Gradient Boosting
3. **Hyperparameter Tuning**: Grid search for optimal parameters
4. **Web Interface**: Create a web app using Flask/Django
5. **Time Series Analysis**: If temporal data is available
6. **Feature Engineering**: Create interaction terms, polynomial features

### Deployment Options
1. **Desktop Application**: Use Tkinter or PyQt
2. **Web Application**: Deploy on Heroku, AWS, or Google Cloud
3. **API Service**: Create REST API using FastAPI
4. **Containerization**: Docker for easy deployment

## Academic References

1. **Linear Regression Theory**: 
   - James, G., et al. (2013). "An Introduction to Statistical Learning"
   
2. **Assumptions of Linear Regression**:
   - Montgomery, D. C., et al. (2012). "Introduction to Linear Regression Analysis"
   
3. **Feature Selection Techniques**:
   - Guyon, I., & Elisseeff, A. (2003). "An Introduction to Variable and Feature Selection"

## License

This project is created for educational purposes. Feel free to use, modify, and distribute for learning and academic projects.

## Author

**Student Name**: [Your Name]
**Course**: Machine Learning
**Institution**: [Your Institution]
**Date**: April 2026

---

**Note**: This project is designed as a comprehensive mini-project for college-level Machine Learning courses. It demonstrates the complete ML workflow from data loading to model deployment with proper documentation and best practices.
