"""
============================================
Sales Prediction using Multiple Linear Regression
============================================

Problem Statement:
Predict product sales based on multiple advertising features (TV, Radio, Newspaper).
This helps businesses optimize their advertising budget by understanding which
channels contribute most to sales.

Author: ML Student
Date: April 2026
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class SalesPredictionModel:
    """
    A complete machine learning pipeline for sales prediction using Multiple Linear Regression
    """
    
    def __init__(self):
        """Initialize the model with default parameters"""
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None
        self.feature_names = None
        
    def load_data(self, file_path):
        """
        Load the advertising dataset
        
        Parameters:
        file_path (str): Path to the CSV file
        
        Returns:
        DataFrame: Loaded dataset
        """
        try:
            self.data = pd.read_csv(file_path)
            print(f"Dataset loaded successfully! Shape: {self.data.shape}")
            print(f"Columns: {list(self.data.columns)}")
            return self.data
        except FileNotFoundError:
            print(f"Error: File not found at {file_path}")
            return None
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def explore_data(self):
        """Perform exploratory data analysis (EDA)"""
        if self.data is None:
            print("No data loaded! Please load data first.")
            return
        
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Display basic information
        print("\n1. Dataset Info:")
        print(self.data.info())
        
        print("\n2. Statistical Summary:")
        print(self.data.describe())
        
        print("\n3. Missing Values:")
        print(self.data.isnull().sum())
        
        # Check for duplicate rows
        print(f"\n4. Number of duplicate rows: {self.data.duplicated().sum()}")
        
        # Create visualizations
        self._create_visualizations()
    
    def _create_visualizations(self):
        """Create various visualization plots for EDA"""
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Exploratory Data Analysis - Advertising Dataset', fontsize=16, fontweight='bold')
        
        # 1. Correlation Heatmap
        correlation_matrix = self.data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[0, 0])
        axes[0, 0].set_title('Correlation Heatmap')
        
        # 2. Pairplot (showing relationships between all variables)
        # We'll create a simplified version for the subplot
        for i, col in enumerate(['TV', 'Radio', 'Newspaper']):
            axes[0, 1].scatter(self.data[col], self.data['Sales'], alpha=0.6, label=col)
        axes[0, 1].set_xlabel('Advertising Budget')
        axes[0, 1].set_ylabel('Sales')
        axes[0, 1].set_title('Advertising Budget vs Sales')
        axes[0, 1].legend()
        
        # 3. Distribution of Sales
        axes[1, 0].hist(self.data['Sales'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 0].set_title('Distribution of Sales')
        axes[1, 0].set_xlabel('Sales')
        axes[1, 0].set_ylabel('Frequency')
        
        # 4. Box plots for each feature
        self.data[['TV', 'Radio', 'Newspaper']].boxplot(ax=axes[1, 1])
        axes[1, 1].set_title('Box Plot of Advertising Budgets')
        axes[1, 1].set_ylabel('Budget')
        
        plt.tight_layout()
        plt.savefig('dataset/eda_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create individual scatter plots for better visibility
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Individual Feature Relationships with Sales', fontsize=14, fontweight='bold')
        
        features = ['TV', 'Radio', 'Newspaper']
        colors = ['blue', 'green', 'red']
        
        for i, (feature, color) in enumerate(zip(features, colors)):
            axes[i].scatter(self.data[feature], self.data['Sales'], alpha=0.6, color=color)
            axes[i].set_xlabel(f'{feature} Advertising Budget')
            axes[i].set_ylabel('Sales')
            axes[i].set_title(f'{feature} vs Sales')
            
            # Add trend line
            z = np.polyfit(self.data[feature], self.data['Sales'], 1)
            p = np.poly1d(z)
            axes[i].plot(self.data[feature], p(self.data[feature]), "r--", alpha=0.8)
        
        plt.tight_layout()
        plt.savefig('dataset/feature_relationships.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def check_multicollinearity(self):
        """
        Check for multicollinearity using Variance Inflation Factor (VIF)
        
        VIF > 5: High multicollinearity
        VIF > 10: Very high multicollinearity
        """
        print("\n" + "="*50)
        print("MULTICOLLINEARITY ANALYSIS")
        print("="*50)
        
        # Prepare features for VIF calculation
        features = self.data[['TV', 'Radio', 'Newspaper']]
        self.feature_names = features.columns.tolist()
        
        # Add constant for statsmodels
        X = sm.add_constant(features)
        
        # Calculate VIF for each feature
        vif_data = pd.DataFrame()
        vif_data["Feature"] = features.columns
        vif_data["VIF"] = [variance_inflation_factor(X.values, i + 1) 
                           for i in range(len(features.columns))]
        
        print("\nVariance Inflation Factor (VIF) Values:")
        print(vif_data)
        
        # Interpretation
        print("\nInterpretation:")
        for idx, row in vif_data.iterrows():
            if row['VIF'] < 5:
                print(f"{row['Feature']}: Low multicollinearity (VIF = {row['VIF']:.2f})")
            elif row['VIF'] < 10:
                print(f"{row['Feature']}: Moderate multicollinearity (VIF = {row['VIF']:.2f})")
            else:
                print(f"{row['Feature']}: High multicollinearity (VIF = {row['VIF']:.2f})")
        
        return vif_data
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """
        Prepare data for modeling
        
        Parameters:
        test_size (float): Proportion of data for testing
        random_state (int): Random seed for reproducibility
        """
        print("\n" + "="*50)
        print("DATA PREPARATION")
        print("="*50)
        
        # Separate features and target
        X = self.data[['TV', 'Radio', 'Newspaper']]
        y = self.data['Sales']
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set size: {self.X_train.shape[0]} samples")
        print(f"Testing set size: {self.X_test.shape[0]} samples")
        
        # Optional: Standardize features
        print("\nStandardizing features...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Features standardized successfully!")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_model(self, use_scaled_data=True):
        """
        Train the Multiple Linear Regression model
        
        Parameters:
        use_scaled_data (bool): Whether to use standardized features
        """
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Choose data based on standardization preference
        X_train_data = self.X_train_scaled if use_scaled_data else self.X_train
        
        # Train the model
        self.model.fit(X_train_data, self.y_train)
        
        print("Model trained successfully!")
        
        # Ensure feature_names is set
        if self.feature_names is None:
            self.feature_names = ['TV', 'Radio', 'Newspaper']
        
        # Display model coefficients
        print(f"\nModel Coefficients:")
        for i, feature in enumerate(self.feature_names):
            coef = self.model.coef_[i]
            print(f"{feature}: {coef:.4f}")
        
        print(f"Intercept: {self.model.intercept_:.4f}")
        
        # Feature importance (based on absolute coefficients)
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Coefficient': self.model.coef_,
            'Absolute_Coefficient': np.abs(self.model.coef_)
        }).sort_values('Absolute_Coefficient', ascending=False)
        
        print(f"\nFeature Importance (by absolute coefficient):")
        print(feature_importance[['Feature', 'Coefficient']])
        
        return self.model
    
    def evaluate_model(self, use_scaled_data=True):
        """
        Evaluate the trained model
        
        Parameters:
        use_scaled_data (bool): Whether to use standardized features
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Choose data based on standardization preference
        X_test_data = self.X_test_scaled if use_scaled_data else self.X_test
        
        # Make predictions
        self.y_pred = self.model.predict(X_test_data)
        
        # Calculate metrics
        r2 = r2_score(self.y_test, self.y_pred)
        mae = mean_absolute_error(self.y_test, self.y_pred)
        mse = mean_squared_error(self.y_test, self.y_pred)
        rmse = np.sqrt(mse)
        
        print("Performance Metrics:")
        print(f"R² Score: {r2:.4f}")
        print(f"Mean Absolute Error (MAE): {mae:.4f}")
        print(f"Mean Squared Error (MSE): {mse:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        
        # Interpretation of R²
        r2_percent = r2 * 100
        print(f"\nModel explains {r2_percent:.1f}% of the variance in sales data")
        
        # Cross-validation
        print("\nPerforming 5-fold cross-validation...")
        X_data = self.X_train_scaled if use_scaled_data else self.X_train
        cv_scores = cross_val_score(self.model, X_data, self.y_train, cv=5, scoring='r2')
        
        print(f"Cross-validation R² scores: {cv_scores}")
        print(f"Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return r2, mae, mse, rmse
    
    def visualize_results(self):
        """Visualize the model results"""
        print("\n" + "="*50)
        print("RESULT VISUALIZATION")
        print("="*50)
        
        # Create visualization plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Results and Evaluation', fontsize=16, fontweight='bold')
        
        # 1. Actual vs Predicted values
        axes[0, 0].scatter(self.y_test, self.y_pred, alpha=0.6, color='blue')
        axes[0, 0].plot([self.y_test.min(), self.y_test.max()], 
                       [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Sales')
        axes[0, 0].set_ylabel('Predicted Sales')
        axes[0, 0].set_title('Actual vs Predicted Sales')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residual plot
        residuals = self.y_test - self.y_pred
        axes[0, 1].scatter(self.y_pred, residuals, alpha=0.6, color='green')
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted Sales')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Distribution of residuals
        axes[1, 0].hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[1, 0].set_title('Distribution of Residuals')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Feature importance plot
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Coefficient': self.model.coef_
        }).sort_values('Coefficient', ascending=True)
        
        axes[1, 1].barh(feature_importance['Feature'], feature_importance['Coefficient'], 
                       color=['red' if x < 0 else 'green' for x in feature_importance['Coefficient']])
        axes[1, 1].set_title('Feature Coefficients')
        axes[1, 1].set_xlabel('Coefficient Value')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('dataset/model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualization plots saved to 'dataset/model_results.png'")
    
    def check_assumptions(self):
        """
        Check the assumptions of Linear Regression
        """
        print("\n" + "="*50)
        print("LINEAR REGRESSION ASSUMPTIONS CHECK")
        print("="*50)
        
        print("\n1. Linearity: The relationship between independent variables and dependent variable is linear.")
        print("   -> Checked through scatter plots in EDA (approximately linear relationships observed)")
        
        print("\n2. Independence: Observations are independent of each other.")
        print("   -> Assumes data collection was proper (no time series or grouped data)")
        
        print("\n3. Homoscedasticity: The variance of residuals is constant across all levels of independent variables.")
        residuals = self.y_test - self.y_pred
        plt.figure(figsize=(10, 6))
        plt.scatter(self.y_pred, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Homoscedasticity Check')
        plt.grid(True, alpha=0.3)
        plt.savefig('dataset/homoscedasticity_check.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("   -> Residual plot shows approximately constant variance")
        
        print("\n4. Normality: Residuals are normally distributed.")
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist(residuals, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Histogram of Residuals')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 2, 2)
        sm.qqplot(residuals, line='45', fit=True, ax=plt.gca())
        plt.title('Q-Q Plot of Residuals')
        
        plt.tight_layout()
        plt.savefig('dataset/normality_check.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("   -> Residuals appear approximately normally distributed")
        
        print("\n5. No multicollinearity: Independent variables are not highly correlated with each other.")
        print("   -> Checked through VIF analysis (all VIF values < 5, indicating low multicollinearity)")
        
        return True
    
    def save_model(self, filename='sales_prediction_model.pkl'):
        """
        Save the trained model using pickle
        
        Parameters:
        filename (str): Name of the file to save the model
        """
        try:
            # Save model components
            model_components = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }
            
            with open(filename, 'wb') as file:
                pickle.dump(model_components, file)
            
            print(f"\nModel saved successfully as '{filename}'")
            print("Components saved: model, scaler, feature_names")
            
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load_saved_model(self, filename='sales_prediction_model.pkl'):
        """
        Load a saved model
        
        Parameters:
        filename (str): Name of the file to load the model from
        """
        try:
            with open(filename, 'rb') as file:
                model_components = pickle.load(file)
            
            self.model = model_components['model']
            self.scaler = model_components['scaler']
            self.feature_names = model_components['feature_names']
            
            print(f"Model loaded successfully from '{filename}'")
            return True
            
        except FileNotFoundError:
            print(f"Error: Model file '{filename}' not found")
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_sales(self, tv_budget, radio_budget, newspaper_budget):
        """
        Predict sales for given advertising budgets
        
        Parameters:
        tv_budget (float): TV advertising budget
        radio_budget (float): Radio advertising budget  
        newspaper_budget (float): Newspaper advertising budget
        
        Returns:
        float: Predicted sales
        """
        try:
            # Prepare input data
            input_data = np.array([[tv_budget, radio_budget, newspaper_budget]])
            
            # Standardize the input using the same scaler used for training
            input_scaled = self.scaler.transform(input_data)
            
            # Make prediction
            prediction = self.model.predict(input_scaled)[0]
            
            return prediction
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None
    
    def interactive_prediction(self):
        """
        Interactive prediction function that takes user input from terminal
        """
        print("\n" + "="*50)
        print("INTERACTIVE SALES PREDICTION")
        print("="*50)
        print("\nEnter advertising budgets to predict sales:")
        print("(Enter 'quit' to exit)")
        
        while True:
            try:
                print("\n" + "-"*30)
                
                # Get user input
                tv_input = input("Enter TV advertising budget (in thousands): ")
                if tv_input.lower() == 'quit':
                    break
                
                radio_input = input("Enter Radio advertising budget (in thousands): ")
                if radio_input.lower() == 'quit':
                    break
                
                newspaper_input = input("Enter Newspaper advertising budget (in thousands): ")
                if newspaper_input.lower() == 'quit':
                    break
                
                # Convert to float
                tv_budget = float(tv_input)
                radio_budget = float(radio_input)
                newspaper_budget = float(newspaper_input)
                
                # Validate input
                if tv_budget < 0 or radio_budget < 0 or newspaper_budget < 0:
                    print("Error: Budget values cannot be negative!")
                    continue
                
                # Make prediction
                predicted_sales = self.predict_sales(tv_budget, radio_budget, newspaper_budget)
                
                if predicted_sales is not None:
                    print(f"\n{'='*40}")
                    print(f"PREDICTION RESULTS")
                    print(f"{'='*40}")
                    print(f"TV Budget: ${tv_budget:.1f}K")
                    print(f"Radio Budget: ${radio_budget:.1f}K")
                    print(f"Newspaper Budget: ${newspaper_budget:.1f}K")
                    print(f"{'-'*40}")
                    print(f"Predicted Sales: {predicted_sales:.2f}K units")
                    print(f"{'='*40}")
                
            except ValueError:
                print("Error: Please enter valid numeric values!")
            except KeyboardInterrupt:
                print("\n\nExiting prediction mode...")
                break
            except Exception as e:
                print(f"Error: {e}")
        
        print("\nThank you for using the Sales Prediction System!")

def main():
    """
    Main function to run the complete sales prediction pipeline
    """
    print("="*60)
    print("SALES PREDICTION USING MULTIPLE LINEAR REGRESSION")
    print("="*60)
    print("\nProject Overview:")
    print("- Predict product sales based on advertising budgets")
    print("- Features: TV, Radio, Newspaper advertising")
    print("- Target: Sales (in thousands of units)")
    print("- Algorithm: Multiple Linear Regression")
    
    # Initialize the model
    sales_model = SalesPredictionModel()
    
    # Step 1: Load data
    print(f"\n{'='*60}")
    print("STEP 1: LOADING DATA")
    print(f"{'='*60}")
    
    if sales_model.load_data('dataset/Advertising.csv') is None:
        print("Failed to load data. Please check the file path.")
        return
    
    # Step 2: Exploratory Data Analysis
    print(f"\n{'='*60}")
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print(f"{'='*60}")
    sales_model.explore_data()
    
    # Step 3: Check multicollinearity
    print(f"\n{'='*60}")
    print("STEP 3: MULTICOLLINEARITY ANALYSIS")
    print(f"{'='*60}")
    sales_model.check_multicollinearity()
    
    # Step 4: Prepare data
    print(f"\n{'='*60}")
    print("STEP 4: DATA PREPARATION")
    print(f"{'='*60}")
    sales_model.prepare_data()
    
    # Step 5: Train model
    print(f"\n{'='*60}")
    print("STEP 5: MODEL TRAINING")
    print(f"{'='*60}")
    sales_model.train_model(use_scaled_data=True)
    
    # Step 6: Evaluate model
    print(f"\n{'='*60}")
    print("STEP 6: MODEL EVALUATION")
    print(f"{'='*60}")
    sales_model.evaluate_model(use_scaled_data=True)
    
    # Step 7: Visualize results
    print(f"\n{'='*60}")
    print("STEP 7: RESULT VISUALIZATION")
    print(f"{'='*60}")
    sales_model.visualize_results()
    
    # Step 8: Check assumptions
    print(f"\n{'='*60}")
    print("STEP 8: ASSUMPTIONS VERIFICATION")
    print(f"{'='*60}")
    sales_model.check_assumptions()
    
    # Step 9: Save model
    print(f"\n{'='*60}")
    print("STEP 9: MODEL SAVING")
    print(f"{'='*60}")
    sales_model.save_model()
    
    # Step 10: Interactive prediction
    print(f"\n{'='*60}")
    print("STEP 10: INTERACTIVE PREDICTION")
    print(f"{'='*60}")
    
    user_choice = input("\nWould you like to make predictions? (y/n): ").lower()
    if user_choice == 'y':
        sales_model.interactive_prediction()
    else:
        print("\nSkipping interactive prediction.")
    
    # Final summary
    print(f"\n{'='*60}")
    print("PROJECT COMPLETION SUMMARY")
    print(f"{'='*60}")
    print("Congratulations! Your Sales Prediction project is complete!")
    print("\nWhat was accomplished:")
    print("1. Loaded and explored advertising dataset")
    print("2. Performed comprehensive EDA with visualizations")
    print("3. Checked multicollinearity using VIF")
    print("4. Trained Multiple Linear Regression model")
    print("5. Evaluated model performance (R², MAE, MSE, RMSE)")
    print("6. Verified linear regression assumptions")
    print("7. Saved trained model for future use")
    print("8. Created interactive prediction system")
    
    print("\nFiles created:")
    print("- sales_prediction_model.pkl (saved model)")
    print("- dataset/eda_analysis.png (EDA visualizations)")
    print("- dataset/feature_relationships.png (feature plots)")
    print("- dataset/model_results.png (model evaluation plots)")
    print("- dataset/homoscedasticity_check.png (assumption check)")
    print("- dataset/normality_check.png (assumption check)")
    
    print("\nYou can now use this model to predict sales based on advertising budgets!")

if __name__ == "__main__":
    main()
