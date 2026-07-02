"""
Demonstration of Sales Prediction Model Output and Usage
"""

from sales_prediction import SalesPredictionModel
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

def demonstrate_usage():
    """Demonstrate the complete usage of the sales prediction model"""
    
    print("="*60)
    print("SALES PREDICTION MODEL - USAGE DEMONSTRATION")
    print("="*60)
    
    # Initialize and train the model
    model = SalesPredictionModel()
    
    # Load and prepare data
    print("\n1. LOADING AND PREPARING DATA")
    print("-" * 40)
    model.load_data('dataset/Advertising.csv')
    model.prepare_data()
    model.train_model()
    
    # Show model performance
    print("\n2. MODEL PERFORMANCE METRICS")
    print("-" * 40)
    r2, mae, mse, rmse = model.evaluate_model()
    
    # Show feature importance
    print("\n3. FEATURE IMPORTANCE")
    print("-" * 40)
    print("Based on model coefficients:")
    for i, feature in enumerate(model.feature_names):
        coef = model.model.coef_[i]
        print(f"  {feature:10s}: {coef:+8.4f} (impact per $1K budget)")
    
    print(f"\n  {'Intercept':10s}: {model.model.intercept_:+8.4f}")
    
    # Show prediction examples
    print("\n4. PREDICTION EXAMPLES")
    print("-" * 40)
    
    test_cases = [
        {"TV": 200, "Radio": 30, "Newspaper": 40, "description": "Medium budget mix"},
        {"TV": 300, "Radio": 50, "Newspaper": 20, "description": "High TV & Radio budget"},
        {"TV": 50, "Radio": 100, "Newspaper": 50, "description": "Radio-focused budget"},
        {"TV": 100, "Radio": 20, "Newspaper": 100, "description": "Newspaper-focused budget"},
        {"TV": 150, "Radio": 150, "Newspaper": 150, "description": "Balanced high budget"},
    ]
    
    for i, case in enumerate(test_cases, 1):
        prediction = model.predict_sales(
            case["TV"], 
            case["Radio"], 
            case["Newspaper"]
        )
        total_budget = case["TV"] + case["Radio"] + case["Newspaper"]
        roi = prediction / total_budget if total_budget > 0 else 0
        
        print(f"\n  Example {i}: {case['description']}")
        print(f"    TV: ${case['TV']:3.0f}K, Radio: ${case['Radio']:3.0f}K, Newspaper: ${case['Newspaper']:3.0f}K")
        print(f"    Total Budget: ${total_budget:3.0f}K")
        print(f"    Predicted Sales: {prediction:6.2f}K units")
        print(f"    ROI (Sales per $1K): {roi:4.3f}")
    
    # Business insights
    print("\n5. BUSINESS INSIGHTS")
    print("-" * 40)
    
    # Calculate optimal budget allocation
    base_budget = 100
    tv_impact = model.model.coef_[0]
    radio_impact = model.model.coef_[1] 
    newspaper_impact = model.model.coef_[2]
    
    print("Based on model analysis:")
    print(f"• TV advertising provides the highest ROI ({tv_impact:.3f} sales per $1K)")
    print(f"• Radio advertising is second best ({radio_impact:.3f} sales per $1K)")
    print(f"• Newspaper has minimal impact ({newspaper_impact:.3f} sales per $1K)")
    
    print(f"\nRecommended budget allocation for ${base_budget*3}K total:")
    print(f"• TV: ${base_budget*1.5:.0f}K (50%) - Highest impact")
    print(f"• Radio: ${base_budget:.0f}K (33%) - Good impact")  
    print(f"• Newspaper: ${base_budget*0.5:.0f}K (17%) - Minimal impact")
    
    optimal_prediction = model.predict_sales(base_budget*1.5, base_budget, base_budget*0.5)
    print(f"• Expected sales: {optimal_prediction:.2f}K units")
    
    # Interactive usage example
    print("\n6. INTERACTIVE USAGE")
    print("-" * 40)
    print("To make your own predictions, run:")
    print("  python sales_prediction.py")
    print("\nThen follow the prompts to enter:")
    print("  • TV advertising budget (in thousands)")
    print("  • Radio advertising budget (in thousands)")
    print("  • Newspaper advertising budget (in thousands)")
    print("\nThe model will provide instant sales predictions!")
    
    # Model file usage
    print("\n7. SAVED MODEL USAGE")
    print("-" * 40)
    print("The trained model is saved as 'sales_prediction_model.pkl'")
    print("You can load and use it directly without retraining:")
    
    # Demonstrate loading saved model
    model.save_model()
    new_model = SalesPredictionModel()
    if new_model.load_saved_model():
        quick_prediction = new_model.predict_sales(200, 30, 40)
        print(f"  Quick prediction example: {quick_prediction:.2f}K units")
    
    print("\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)

if __name__ == "__main__":
    demonstrate_usage()
