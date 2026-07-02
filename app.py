"""
Flask Web Application for Sales Prediction
Interactive web interface for sales prediction using Multiple Linear Regression
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
from sales_prediction import SalesPredictionModel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io
import base64

app = Flask(__name__)

# Global model instance
model = None

def initialize_model():
    """Initialize and train the model"""
    global model
    if model is None:
        model = SalesPredictionModel()
        model.load_data('dataset/Advertising.csv')
        model.prepare_data()
        model.train_model()
        
        # Try to load saved model if exists
        if os.path.exists('sales_prediction_model.pkl'):
            model.load_saved_model('sales_prediction_model.pkl')

def create_prediction_plot(tv, radio, newspaper, prediction):
    """Create a visualization for the prediction"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Budget allocation pie chart
    budgets = [tv, radio, newspaper]
    labels = ['TV', 'Radio', 'Newspaper']
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    
    ax1.pie(budgets, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax1.set_title('Budget Allocation')
    
    # Feature importance bar chart
    coefficients = model.model.coef_
    features = model.feature_names
    
    bars = ax2.bar(features, coefficients, color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
    ax2.set_title('Feature Impact on Sales')
    ax2.set_ylabel('Sales per $1K Budget')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, coef in zip(bars, coefficients):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{coef:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
    img_buffer.seek(0)
    plot_data = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close()
    
    return plot_data

def create_model_performance_plot():
    """Create model performance visualization"""
    # Load data for visualization
    data = pd.read_csv('dataset/Advertising.csv')
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Model Performance Analysis', fontsize=16, fontweight='bold')
    
    # 1. Actual vs Predicted scatter plot
    X = data[['TV', 'Radio', 'Newspaper']]
    y = data['Sales']
    
    # Use the trained model to make predictions
    X_scaled = model.scaler.transform(X)
    y_pred = model.model.predict(X_scaled)
    
    axes[0, 0].scatter(y, y_pred, alpha=0.6, color='blue')
    axes[0, 0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Sales')
    axes[0, 0].set_ylabel('Predicted Sales')
    axes[0, 0].set_title('Actual vs Predicted Sales')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Residual plot
    residuals = y - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6, color='green')
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Predicted Sales')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residual Plot')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Feature correlations
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
               square=True, ax=axes[1, 0])
    axes[1, 0].set_title('Feature Correlation Heatmap')
    
    # 4. Distribution of Sales
    axes[1, 1].hist(data['Sales'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1, 1].set_title('Distribution of Sales')
    axes[1, 1].set_xlabel('Sales')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
    img_buffer.seek(0)
    plot_data = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close()
    
    return plot_data

@app.route('/')
def home():
    """Home page with prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        tv = float(request.form['tv'])
        radio = float(request.form['radio'])
        newspaper = float(request.form['newspaper'])
        
        # Validate inputs
        if tv < 0 or radio < 0 or newspaper < 0:
            return jsonify({
                'error': 'Budget values cannot be negative!'
            })
        
        # Make prediction
        prediction = model.predict_sales(tv, radio, newspaper)
        
        # Create visualization
        plot_data = create_prediction_plot(tv, radio, newspaper, prediction)
        
        # Calculate additional metrics
        total_budget = tv + radio + newspaper
        roi = prediction / total_budget if total_budget > 0 else 0
        
        return jsonify({
            'prediction': round(prediction, 2),
            'total_budget': round(total_budget, 2),
            'roi': round(roi, 3),
            'plot': plot_data,
            'tv': tv,
            'radio': radio,
            'newspaper': newspaper
        })
        
    except ValueError:
        return jsonify({
            'error': 'Please enter valid numeric values!'
        })
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        })

@app.route('/model-info')
def model_info():
    """Model information and performance page"""
    try:
        # Get model metrics
        r2, mae, mse, rmse = model.evaluate_model()
        
        # Create performance plot
        performance_plot = create_model_performance_plot()
        
        # Feature importance
        feature_importance = []
        for i, feature in enumerate(model.feature_names):
            feature_importance.append({
                'feature': feature,
                'coefficient': round(model.model.coef_[i], 4),
                'impact': 'High' if abs(model.model.coef_[i]) > 2 else 'Medium' if abs(model.model.coef_[i]) > 1 else 'Low'
            })
        
        return render_template('model_info.html',
                           r2_score=round(r2, 4),
                           mae=round(mae, 4),
                           mse=round(mse, 4),
                           rmse=round(rmse, 4),
                           performance_plot=performance_plot,
                           feature_importance=feature_importance,
                           intercept=round(model.model.intercept_, 4))
        
    except Exception as e:
        return f"Error loading model info: {str(e)}"

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        tv = data['tv']
        radio = data['radio']
        newspaper = data['newspaper']
        
        prediction = model.predict_sales(tv, radio, newspaper)
        
        return jsonify({
            'prediction': prediction,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        })

if __name__ == '__main__':
    initialize_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
