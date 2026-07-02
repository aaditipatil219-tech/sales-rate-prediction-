"""
Quick demonstration of sales prediction with example budgets
"""

from sales_prediction import SalesPredictionModel

def demonstrate_predictions():
    """Demonstrate sales predictions with different budget scenarios"""
    
    print("="*60)
    print("SALES PREDICTION DEMONSTRATION")
    print("="*60)
    print("\nEnter advertising budgets (in thousands of dollars) to predict sales.")
    print("TV advertising typically provides the highest ROI.")
    print("="*60)
    
    # Initialize and train model
    model = SalesPredictionModel()
    model.load_data('dataset/Advertising.csv')
    model.prepare_data()
    model.train_model()
    
    # Example scenarios with different budget allocations
    scenarios = [
        {
            "name": "Balanced Budget",
            "tv": 150, "radio": 100, "newspaper": 50,
            "description": "Equal distribution across channels"
        },
        {
            "name": "TV-Focused (Recommended)",
            "tv": 200, "radio": 60, "newspaper": 40,
            "description": "Higher TV allocation for maximum ROI"
        },
        {
            "name": "Radio-Heavy",
            "tv": 80, "radio": 150, "newspaper": 70,
            "description": "Focus on radio advertising"
        },
        {
            "name": "Minimal Budget",
            "tv": 50, "radio": 25, "newspaper": 25,
            "description": "Low budget allocation"
        },
        {
            "name": "High-End Budget",
            "tv": 300, "radio": 150, "newspaper": 100,
            "description": "Large budget for maximum sales"
        }
    ]
    
    print(f"\n{'Scenario':<20} {'TV':<8} {'Radio':<8} {'Newspaper':<10} {'Total':<8} {'Predicted':<12} {'ROI':<8}")
    print("-" * 80)
    
    for scenario in scenarios:
        tv = scenario["tv"]
        radio = scenario["radio"]
        newspaper = scenario["newspaper"]
        total = tv + radio + newspaper
        
        # Make prediction
        prediction = model.predict_sales(tv, radio, newspaper)
        roi = prediction / total if total > 0 else 0
        
        print(f"{scenario['name']:<20} ${tv:<7} ${radio:<7} ${newspaper:<9} ${total:<7} {prediction:<11.2f} {roi:<7.3f}")
    
    print("\n" + "="*60)
    print("INTERACTIVE PREDICTION")
    print("="*60)
    print("\nNow you can enter your own budgets:")
    
    # Interactive prediction
    while True:
        try:
            print("\n" + "-"*40)
            print("Enter advertising budgets (in thousands):")
            
            tv_input = input("TV Budget ($K) [or 'quit' to exit]: ")
            if tv_input.lower() == 'quit':
                break
                
            radio_input = input("Radio Budget ($K): ")
            if radio_input.lower() == 'quit':
                break
                
            newspaper_input = input("Newspaper Budget ($K): ")
            if newspaper_input.lower() == 'quit':
                break
            
            # Convert to float and validate
            tv = float(tv_input)
            radio = float(radio_input)
            newspaper = float(newspaper_input)
            
            if tv < 0 or radio < 0 or newspaper < 0:
                print("❌ Error: Budget values cannot be negative!")
                continue
            
            total = tv + radio + newspaper
            
            # Make prediction
            prediction = model.predict_sales(tv, radio, newspaper)
            roi = prediction / total if total > 0 else 0
            
            # Display results
            print(f"\n{'='*50}")
            print("🎯 PREDICTION RESULTS")
            print(f"{'='*50}")
            print(f"📺 TV Budget:       ${tv:.1f}K ({tv/total*100:.1f}%)")
            print(f"📻 Radio Budget:    ${radio:.1f}K ({radio/total*100:.1f}%)")
            print(f"📰 Newspaper Budget: ${newspaper:.1f}K ({newspaper/total*100:.1f}%)")
            print(f"💰 Total Budget:    ${total:.1f}K")
            print(f"📈 Predicted Sales: {prediction:.2f}K units")
            print(f"📊 ROI (per $1K):   {roi:.3f}")
            
            # Business recommendation
            if roi > 0.08:
                print("✅ Excellent ROI! This budget allocation is very effective.")
            elif roi > 0.06:
                print("👍 Good ROI! This is a solid budget allocation.")
            elif roi > 0.04:
                print("⚠️  Moderate ROI. Consider increasing TV budget for better results.")
            else:
                print("❌ Low ROI. Recommend reallocating budget to TV advertising.")
            
            print(f"{'='*50}")
            
        except ValueError:
            print("❌ Error: Please enter valid numeric values!")
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n👋 Thank you for using the Sales Prediction System!")

if __name__ == "__main__":
    demonstrate_predictions()
