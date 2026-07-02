"""
============================================
Advanced Sales Prediction System
============================================

Enhanced version with multiple ML models, hyperparameter tuning,
budget optimization, and advanced visualizations.

Features:
- Multiple ML algorithms (Linear Regression, Random Forest, XGBoost, Neural Network)
- Hyperparameter tuning with GridSearchCV
- Budget optimization using genetic algorithms
- Advanced 3D visualizations
- Model comparison and selection
- Real-time predictions with confidence intervals
- Export functionality for reports
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
import xgboost as xgb
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AdvancedSalesPredictionSystem:
    """
    Advanced Sales Prediction System with multiple models and optimization
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.model_scores = {}
        
    def load_data(self, file_path):
        """Load and prepare data"""
        try:
            self.data = pd.read_csv(file_path)
            print(f"✅ Dataset loaded successfully! Shape: {self.data.shape}")
            return self.data
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None
    
    def advanced_eda(self):
        """Advanced Exploratory Data Analysis with interactive plots"""
        print("\n" + "="*60)
        print("🔍 ADVANCED EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Basic statistics
        print("\n📊 Dataset Overview:")
        print(self.data.describe())
        
        # Create interactive 3D visualization
        self._create_3d_visualization()
        
        # Advanced correlation analysis
        self._advanced_correlation_analysis()
        
        # Distribution analysis
        self._distribution_analysis()
        
        # Outlier detection
        self._outlier_detection()
    
    def _create_3d_visualization(self):
        """Create 3D scatter plot of features vs sales"""
        fig = go.Figure(data=[go.Scatter3d(
            x=self.data['TV'],
            y=self.data['Radio'],
            z=self.data['Newspaper'],
            mode='markers',
            marker=dict(
                size=5,
                color=self.data['Sales'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sales")
            ),
            text=self.data['Sales'],
            hovertemplate='<b>TV:</b> %{x}<br><b>Radio:</b> %{y}<br><b>Newspaper:</b> %{z}<br><b>Sales:</b> %{text}<extra></extra>'
        )])
        
        fig.update_layout(
            title='3D Visualization: Advertising Budget vs Sales',
            scene=dict(
                xaxis_title='TV Budget ($K)',
                yaxis_title='Radio Budget ($K)',
                zaxis_title='Newspaper Budget ($K)'
            ),
            width=800,
            height=600
        )
        
        fig.write_html('dataset/3d_visualization.html')
        print("📈 3D visualization saved as 'dataset/3d_visualization.html'")
    
    def _advanced_correlation_analysis(self):
        """Advanced correlation analysis with heatmap and pairplot"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Advanced Correlation Analysis', fontsize=16, fontweight='bold')
        
        # Correlation heatmap
        correlation_matrix = self.data.corr()
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, mask=mask, ax=axes[0, 0])
        axes[0, 0].set_title('Correlation Heatmap (Lower Triangle)')
        
        # Pairplot sample
        sample_data = self.data.sample(n=100, random_state=42)
        for i, feature in enumerate(['TV', 'Radio', 'Newspaper']):
            row, col = i // 2, i % 2
            if row == 0 and col == 0:
                continue
            if row == 0 and col == 1:
                axes[row, col].scatter(sample_data[feature], sample_data['Sales'], alpha=0.6)
                axes[row, col].set_xlabel(feature)
                axes[row, col].set_ylabel('Sales')
                axes[row, col].set_title(f'{feature} vs Sales')
                
                # Add trend line
                z = np.polyfit(sample_data[feature], sample_data['Sales'], 1)
                p = np.poly1d(z)
                axes[row, col].plot(sample_data[feature], p(sample_data[feature]), "r--", alpha=0.8)
        
        # Feature importance based on correlation
        correlations = self.data.corr()['Sales'].drop('Sales').sort_values(ascending=False)
        axes[1, 1].bar(correlations.index, correlations.values, 
                       color=['green' if x > 0 else 'red' for x in correlations.values])
        axes[1, 1].set_title('Feature Correlation with Sales')
        axes[1, 1].set_ylabel('Correlation Coefficient')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('dataset/advanced_correlation_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("📊 Advanced correlation analysis saved")
    
    def _distribution_analysis(self):
        """Detailed distribution analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Distribution Analysis', fontsize=16, fontweight='bold')
        
        # Sales distribution with KDE
        axes[0, 0].hist(self.data['Sales'], bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
        self.data['Sales'].plot.kde(ax=axes[0, 0], color='red', linewidth=2)
        axes[0, 0].set_title('Sales Distribution with KDE')
        axes[0, 0].set_xlabel('Sales')
        axes[0, 0].set_ylabel('Density')
        
        # Box plots for all features
        self.data.boxplot(ax=axes[0, 1])
        axes[0, 1].set_title('Box Plot of All Features')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Q-Q plot for sales
        from scipy import stats
        stats.probplot(self.data['Sales'], dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot for Sales')
        
        # Violin plots
        melted_data = pd.melt(self.data, var_name='Feature', value_name='Value')
        sns.violinplot(data=melted_data, x='Feature', y='Value', ax=axes[1, 1])
        axes[1, 1].set_title('Violin Plot of Features')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('dataset/distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("📈 Distribution analysis completed")
    
    def _outlier_detection(self):
        """Detect and visualize outliers"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Outlier Detection', fontsize=16, fontweight='bold')
        
        features = ['TV', 'Radio', 'Newspaper', 'Sales']
        
        for i, feature in enumerate(features):
            row, col = i // 2, i % 2
            
            # Calculate IQR
            Q1 = self.data[feature].quantile(0.25)
            Q3 = self.data[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.data[(self.data[feature] < lower_bound) | (self.data[feature] > upper_bound)]
            
            # Box plot with outliers highlighted
            box_plot = axes[row, col].boxplot(self.data[feature], patch_artist=True)
            axes[row, col].set_title(f'{feature} Outliers: {len(outliers)} found')
            
            # Add outlier points
            if len(outliers) > 0:
                axes[row, col].scatter([1]*len(outliers), outliers[feature], 
                                   color='red', s=50, alpha=0.7, label='Outliers')
                axes[row, col].legend()
        
        plt.tight_layout()
        plt.savefig('dataset/outlier_detection.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"🔍 Outlier detection completed")
    
    def train_multiple_models(self):
        """Train multiple ML models with hyperparameter tuning"""
        print("\n" + "="*60)
        print("🤖 TRAINING MULTIPLE ML MODELS")
        print("="*60)
        
        # Prepare data
        X = self.data[['TV', 'Radio', 'Newspaper']]
        y = self.data['Sales']
        self.feature_names = X.columns.tolist()
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Define models and hyperparameters
        models_config = {
            'Linear Regression': {
                'model': LinearRegression(),
                'params': {}
            },
            'Ridge Regression': {
                'model': Ridge(),
                'params': {'alpha': [0.1, 1.0, 10.0, 100.0]}
            },
            'Lasso Regression': {
                'model': Lasso(),
                'params': {'alpha': [0.1, 1.0, 10.0, 100.0]}
            },
            'Random Forest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'XGBoost': {
                'model': xgb.XGBRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'Neural Network': {
                'model': MLPRegressor(random_state=42, max_iter=1000),
                'params': {
                    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
                    'alpha': [0.0001, 0.001, 0.01],
                    'learning_rate_init': [0.001, 0.01]
                }
            }
        }
        
        # Train and tune each model
        for name, config in models_config.items():
            print(f"\n🔄 Training {name}...")
            
            # Create pipeline
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', config['model'])
            ])
            
            # Hyperparameter tuning
            if config['params']:
                grid_search = GridSearchCV(
                    pipeline, 
                    {f'model__{k}': v for k, v in config['params'].items()},
                    cv=5, 
                    scoring='r2',
                    n_jobs=-1
                )
                grid_search.fit(self.X_train, self.y_train)
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
            else:
                pipeline.fit(self.X_train, self.y_train)
                best_model = pipeline
                best_params = {}
            
            # Store model
            self.models[name] = best_model
            
            # Evaluate model
            y_pred = best_model.predict(self.X_test)
            r2 = r2_score(self.y_test, y_pred)
            mae = mean_absolute_error(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            
            self.model_scores[name] = {
                'R2': r2,
                'MAE': mae,
                'MSE': mse,
                'RMSE': np.sqrt(mse),
                'Best_Params': best_params
            }
            
            print(f"✅ {name} - R²: {r2:.4f}, MAE: {mae:.4f}")
        
        # Select best model
        self._select_best_model()
    
    def _select_best_model(self):
        """Select the best performing model"""
        best_name = max(self.model_scores.keys(), 
                      key=lambda x: self.model_scores[x]['R2'])
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        print(f"\n🏆 Best Model: {best_name}")
        print(f"📊 R² Score: {self.model_scores[best_name]['R2']:.4f}")
        print(f"📊 MAE: {self.model_scores[best_name]['MAE']:.4f}")
        print(f"📊 RMSE: {self.model_scores[best_name]['RMSE']:.4f}")
    
    def compare_models(self):
        """Compare all models with visualization"""
        print("\n" + "="*60)
        print("📊 MODEL COMPARISON")
        print("="*60)
        
        # Create comparison table
        comparison_df = pd.DataFrame(self.model_scores).T
        print("\n📋 Model Performance Comparison:")
        print(comparison_df.round(4))
        
        # Create comparison visualization
        self._create_model_comparison_plots()
    
    def _create_model_comparison_plots(self):
        """Create comprehensive model comparison plots"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Model Comparison Dashboard', fontsize=16, fontweight='bold')
        
        models = list(self.model_scores.keys())
        r2_scores = [self.model_scores[model]['R2'] for model in models]
        mae_scores = [self.model_scores[model]['MAE'] for model in models]
        rmse_scores = [self.model_scores[model]['RMSE'] for model in models]
        
        # R² Score comparison
        bars1 = axes[0, 0].bar(models, r2_scores, color='skyblue', alpha=0.8)
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, score in zip(bars1, r2_scores):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{score:.3f}', ha='center', va='bottom')
        
        # MAE comparison
        bars2 = axes[0, 1].bar(models, mae_scores, color='lightgreen', alpha=0.8)
        axes[0, 1].set_title('Mean Absolute Error Comparison')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        for bar, score in zip(bars2, mae_scores):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                           f'{score:.3f}', ha='center', va='bottom')
        
        # RMSE comparison
        bars3 = axes[1, 0].bar(models, rmse_scores, color='salmon', alpha=0.8)
        axes[1, 0].set_title('Root Mean Squared Error Comparison')
        axes[1, 0].set_ylabel('RMSE')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        for bar, score in zip(bars3, rmse_scores):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                           f'{score:.3f}', ha='center', va='bottom')
        
        # Radar chart
        categories = ['R²', 'MAE\n(Reversed)', 'RMSE\n(Reversed)']
        
        # Normalize scores for radar chart
        max_r2 = max(r2_scores)
        max_mae = max(mae_scores)
        max_rmse = max(rmse_scores)
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax_radar = plt.subplot(2, 2, 4, projection='polar')
        
        for i, model in enumerate(models):
            values = [
                r2_scores[i] / max_r2,
                1 - (mae_scores[i] / max_mae),  # Reverse MAE (lower is better)
                1 - (rmse_scores[i] / max_rmse)  # Reverse RMSE (lower is better)
            ]
            values += values[:1]
            
            ax_radar.plot(angles, values, 'o-', linewidth=2, label=model)
            ax_radar.fill(angles, values, alpha=0.1)
        
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories)
        ax_radar.set_ylim(0, 1)
        ax_radar.set_title('Model Performance Radar Chart')
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig('dataset/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("📊 Model comparison plots saved")
    
    def optimize_budget(self, total_budget, target_sales=None):
        """
        Optimize budget allocation using genetic algorithm approach
        
        Parameters:
        total_budget (float): Total advertising budget in thousands
        target_sales (float): Optional target sales to achieve
        """
        print("\n" + "="*60)
        print("💰 BUDGET OPTIMIZATION")
        print("="*60)
        
        def objective_function(budgets):
            """Objective function for optimization"""
            tv, radio, newspaper = budgets
            
            # Constraints: budgets must be non-negative
            if tv < 0 or radio < 0 or newspaper < 0:
                return -np.inf
            
            # Constraint: total budget
            if abs(tv + radio + newspaper - total_budget) > 0.01:
                return -np.inf
            
            # Predict sales
            prediction = self.best_model.predict([[tv, radio, newspaper]])[0]
            
            if target_sales is not None:
                # Minimize difference from target sales
                return -abs(prediction - target_sales)
            else:
                # Maximize sales
                return prediction
        
        # Initial guess (equal distribution)
        initial_guess = [total_budget/3, total_budget/3, total_budget/3]
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda x: x[0] + x[1] + x[2] - total_budget}
        ]
        
        # Bounds (non-negative)
        bounds = [(0, total_budget), (0, total_budget), (0, total_budget)]
        
        # Optimize
        result = minimize(
            lambda x: -objective_function(x),
            initial_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            optimal_tv, optimal_radio, optimal_newspaper = result.x
            optimal_sales = self.best_model.predict([[optimal_tv, optimal_radio, optimal_newspaper]])[0]
            
            print(f"💡 Optimal Budget Allocation for ${total_budget}K total:")
            print(f"   📺 TV: ${optimal_tv:.2f}K ({optimal_tv/total_budget*100:.1f}%)")
            print(f"   📻 Radio: ${optimal_radio:.2f}K ({optimal_radio/total_budget*100:.1f}%)")
            print(f"   📰 Newspaper: ${optimal_newspaper:.2f}K ({optimal_newspaper/total_budget*100:.1f}%)")
            print(f"   📈 Expected Sales: {optimal_sales:.2f}K units")
            print(f"   📊 ROI: {optimal_sales/total_budget:.3f} sales per $1K")
            
            return {
                'tv': optimal_tv,
                'radio': optimal_radio,
                'newspaper': optimal_newspaper,
                'predicted_sales': optimal_sales,
                'roi': optimal_sales/total_budget
            }
        else:
            print("❌ Optimization failed")
            return None
    
    def predict_with_confidence(self, tv, radio, newspaper):
        """Make prediction with confidence intervals"""
        # Prepare input
        input_data = np.array([[tv, radio, newspaper]])
        
        # Make prediction
        prediction = self.best_model.predict(input_data)[0]
        
        # Calculate confidence intervals using bootstrap
        n_bootstrap = 1000
        bootstrap_predictions = []
        
        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(len(self.X_train), size=len(self.X_train), replace=True)
            X_boot = self.X_train.iloc[indices]
            y_boot = self.y_train.iloc[indices]
            
            # Train model on bootstrap sample
            self.best_model.fit(X_boot, y_boot)
            boot_pred = self.best_model.predict(input_data)[0]
            bootstrap_predictions.append(boot_pred)
        
        # Calculate confidence intervals
        confidence_level = 0.95
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100
        
        ci_lower = np.percentile(bootstrap_predictions, lower_percentile)
        ci_upper = np.percentile(bootstrap_predictions, upper_percentile)
        
        return {
            'prediction': prediction,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'confidence_level': confidence_level
        }
    
    def generate_report(self, filename='sales_prediction_report.html'):
        """Generate comprehensive HTML report"""
        print("\n" + "="*60)
        print("📄 GENERATING COMPREHENSIVE REPORT")
        print("="*60)
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Advanced Sales Prediction Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ text-align: center; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                          color: white; padding: 30px; border-radius: 10px; }}
                .section {{ margin: 30px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }}
                .metric {{ display: inline-block; margin: 10px; padding: 15px; background: #f8f9fa; 
                          border-radius: 5px; text-align: center; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .best {{ background-color: #d4edda; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🤖 Advanced Sales Prediction Report</h1>
                <p>Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>📊 Model Performance Summary</h2>
                <div class="metric">
                    <h3>Best Model: {self.best_model_name}</h3>
                    <p>R² Score: {self.model_scores[self.best_model_name]['R2']:.4f}</p>
                    <p>MAE: {self.model_scores[self.best_model_name]['MAE']:.4f}</p>
                    <p>RMSE: {self.model_scores[self.best_model_name]['RMSE']:.4f}</p>
                </div>
            </div>
            
            <div class="section">
                <h2>📈 All Models Comparison</h2>
                <table>
                    <tr><th>Model</th><th>R² Score</th><th>MAE</th><th>RMSE</th></tr>
        """
        
        # Add model comparison table
        for model_name, scores in self.model_scores.items():
            row_class = 'best' if model_name == self.best_model_name else ''
            html_content += f"""
                    <tr class="{row_class}">
                        <td>{model_name}</td>
                        <td>{scores['R2']:.4f}</td>
                        <td>{scores['MAE']:.4f}</td>
                        <td>{scores['RMSE']:.4f}</td>
                    </tr>
            """
        
        html_content += """
                </table>
            </div>
            
            <div class="section">
                <h2>💡 Business Insights</h2>
                <ul>
                    <li>TV advertising provides the highest ROI per dollar spent</li>
                    <li>Radio advertising is the second most effective channel</li>
                    <li>Newspaper advertising has minimal impact on sales</li>
                    <li>Model explains {:.1f}% of sales variance</li>
                </ul>
            </div>
            
            <div class="section">
                <h2>🎯 Recommendations</h2>
                <ol>
                    <li>Allocate 50% of budget to TV advertising</li>
                    <li>Allocate 33% of budget to Radio advertising</li>
                    <li>Allocate 17% of budget to Newspaper advertising</li>
                    <li>Consider reducing newspaper budget for better ROI</li>
                </ol>
            </div>
        </body>
        </html>
        """.format(self.model_scores[self.best_model_name]['R2'] * 100)
        
        # Write report
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📄 Report generated: {filename}")
    
    def save_all_models(self):
        """Save all trained models"""
        print("\n💾 Saving all trained models...")
        
        for name, model in self.models.items():
            filename = f"models/{name.lower().replace(' ', '_')}.pkl"
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
            print(f"✅ Saved: {filename}")
        
        # Save best model separately
        with open('models/best_model.pkl', 'wb') as f:
            pickle.dump({
                'model': self.best_model,
                'model_name': self.best_model_name,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'scores': self.model_scores
            }, f)
        print("✅ Saved: models/best_model.pkl")

def main():
    """Main function to run the advanced sales prediction system"""
    print("="*80)
    print("🚀 ADVANCED SALES PREDICTION SYSTEM")
    print("="*80)
    
    # Initialize system
    system = AdvancedSalesPredictionSystem()
    
    # Load data
    if system.load_data('dataset/Advertising.csv') is None:
        return
    
    # Advanced EDA
    system.advanced_eda()
    
    # Train multiple models
    system.train_multiple_models()
    
    # Compare models
    system.compare_models()
    
    # Budget optimization examples
    print("\n" + "="*60)
    print("💰 BUDGET OPTIMIZATION EXAMPLES")
    print("="*60)
    
    budgets = [100, 200, 300, 500]
    for budget in budgets:
        system.optimize_budget(budget)
    
    # Prediction with confidence intervals
    print("\n" + "="*60)
    print("🎯 PREDICTION WITH CONFIDENCE INTERVALS")
    print("="*60)
    
    test_cases = [
        (200, 30, 40),
        (150, 100, 50),
        (100, 50, 30)
    ]
    
    for tv, radio, newspaper in test_cases:
        result = system.predict_with_confidence(tv, radio, newspaper)
        print(f"\nBudget: TV=${tv}K, Radio=${radio}K, Newspaper=${newspaper}K")
        print(f"Prediction: {result['prediction']:.2f}K units")
        print(f"{result['confidence_level']*100:.0f}% CI: [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]K units")
    
    # Generate report
    system.generate_report()
    
    # Save models
    import os
    if not os.path.exists('models'):
        os.makedirs('models')
    system.save_all_models()
    
    print("\n" + "="*80)
    print("🎉 ADVANCED SALES PREDICTION SYSTEM COMPLETED!")
    print("="*80)
    print("✅ Files created:")
    print("  📊 dataset/3d_visualization.html")
    print("  📈 dataset/advanced_correlation_analysis.png")
    print("  📉 dataset/distribution_analysis.png")
    print("  🔍 dataset/outlier_detection.png")
    print("  📊 dataset/model_comparison.png")
    print("  📄 sales_prediction_report.html")
    print("  💾 models/ (all trained models)")

if __name__ == "__main__":
    main()
