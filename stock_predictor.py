import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    r2_score
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.models = {
            'linear_regression': LinearRegression(),
             'random_forest': RandomForestRegressor(
                n_estimators=200, max_depth=10,
                random_state=42
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=200, max_depth=5,
                learning_rate=0.1, random_state=42
            )
        }
    
    def load_data(self, symbol='AAPL', period='2y'):
        """Load stock data using yfinance"""
        try:
            import yfinance as yf
            df = yf.download(symbol, period=period)
            df = df.reset_index()
            return df
        except ImportError:
            # Sample data if yfinance not installed
            dates = pd.date_range(
                start='2022-01-01', periods=500, freq='D'
            )
            np.random.seed(42)
            price = 150 + np.cumsum(
                np.random.randn(500) * 2
            )
            df = pd.DataFrame({
                'Date': dates,
                'Open': price + np.random.randn(500),
                'High': price + abs(np.random.randn(500)),
                'Low': price - abs(np.random.randn(500)),
                'Close': price,
                'Volume': np.random.randint(
                    10000000, 80000000, 500
                )
            })
            return df
    
    def create_features(self, df):
        """Create technical analysis features"""
           df = df.copy()
        
        # ── Price-based features ──
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_Pct'] = (
            df['Close'] - df['Open']
        ) / df['Open']
        
        # ── Moving Averages ──
        for window in [5, 10, 20, 50]:
            df[f'MA_{window}'] = (
                df['Close'].rolling(window=window).mean()
            )
            df[f'MA_{window}_slope'] = (
                df[f'MA_{window}'].diff()
            )
        
        # ── Exponential Moving Average ──
        for span in [12, 26]:
            df[f'EMA_{span}'] = (
                df['Close'].ewm(span=span).mean()
              )
        
        # ── MACD ──
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = (
            df['MACD'].ewm(span=9).mean()
        )
        df['MACD_Histogram'] = (
            df['MACD'] - df['MACD_Signal']
        )
        
        # ── Bollinger Bands ──
        df['BB_Middle'] = (
            df['Close'].rolling(window=20).mean()
        )
         bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (2 * bb_std)
        df['BB_Lower'] = df['BB_Middle'] - (2 * bb_std)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        df['BB_Position'] = (
            (df['Close'] - df['BB_Lower']) / 
            df['BB_Width']
        )
        
        # ── RSI (Relative Strength Index) ──
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(
            window=14
        ).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(
            window=14
        ).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # ── Volatility ──
        df['Volatility_10'] = (
            df['Close'].rolling(window=10).std()
        )
        df['Volatility_20'] = (
            df['Close'].rolling(window=20).std()
         )
        
        # ── Volume features ──
        df['Volume_MA_10'] = (
            df['Volume'].rolling(window=10).mean()
        )
        df['Volume_Ratio'] = (
            df['Volume'] / df['Volume_MA_10']
        )
        
        # ── Lag features ──
        for lag in [1, 2, 3, 5, 10]:
            df[f'Close_Lag_{lag}'] = (
                df['Close'].shift(lag)
            )
            df[f'Return_Lag_{lag}'] = (
                df['Price_Change'].shift(lag)
            )
        
        # ── Date features ──
        if 'Date' in df.columns:
            df['Day_of_Week'] = pd.to_datetime(
                df['Date']
            ).dt.dayofweek
            df['Month'] = pd.to_datetime(
                df['Date']
             ).dt.month
            df['Quarter'] = pd.to_datetime(
                df['Date']
            ).dt.quarter
        
        # ── Target: Next day's close ──
        df['Target'] = df['Close'].shift(-1)
        
        # Drop NaN rows
        df = df.dropna()
        
        return df
    
    def train_and_evaluate(self, df):
        """Train models and compare performance"""
        
        df = self.create_features(df)
        
        # Features and target
        feature_columns = [
            col for col in df.columns 
            if col not in ['Date', 'Target', 'Close']
            and df[col].dtype in ['float64', 'int64']
        ]
        
        X = df[feature_columns].values
        y = df['Target'].values
        
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("=" * 60)
        print(" STOCK PREDICTOR - MODEL COMPARISON")
        print("=" * 60)
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples:  {len(X_test)}")
        print(f"Features:         {len(feature_columns)}")
        print("=" * 60)
        
        results = {}
        best_score = -1
        
        for name, model in self.models.items():
            # Train
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred = model.predict(X_test_scaled)
         mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(
                mean_squared_error(y_test, y_pred)
            )
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(
                np.abs((y_test - y_pred) / y_test)
            ) * 100
            
            results[name] = {
                'MAE': round(mae, 2),
                'RMSE': round(rmse, 2),
                'R2': round(r2, 4),
                'MAPE': round(mape, 2),
                'predictions': y_pred
            }
            
            print(f"\n {name.upper()}")
            print(f"   MAE:  ${mae:.2f}")
            print(f"   RMSE: ${rmse:.2f}")
            print(f"   R²:   {r2:.4f}")
            print(f"   MAPE: {mape:.2f}%")

             if r2 > best_score:
                best_score = r2
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n BEST: {self.best_model_name} "
              f"(R² = {best_score:.4f})")
        
        return results
    
    def predict_next_day(self, df):
        """Predict next day's price"""
        
        df_features = self.create_features(df)
        latest = df_features.iloc[-1:]
        
        feature_columns = [
            col for col in df_features.columns 
            if col not in ['Date', 'Target', 'Close']
            and df_features[col].dtype in ['float64', 'int64']
        ]
        
        X_latest = latest[feature_columns].values
        X_latest_scaled = self.scaler.transform(X_latest)
        
        prediction = self.best_model.predict(
            X_latest_scaled
        )[0]
        
        current_price = df['Close'].iloc[-1]
        change = prediction - current_price
        change_pct = (change / current_price) * 100
        
        return {
            'current_price': round(current_price, 2),
            'predicted_price': round(prediction, 2),
            'expected_change': round(change, 2),
            'expected_change_pct': round(change_pct, 2),
            'direction': '📈 UP' if change > 0 
                        else '📉 DOWN',
            'confidence': 'high' if abs(change_pct) > 2 
                         else 'medium'
        }
    
    def visualize(self, df, results):
        """Plot results"""
       df_features = self.create_features(df)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Price chart with predictions
        axes[0, 0].plot(
            df['Close'].values[-100:], 
            label='Actual', color='blue'
        )
        axes[0, 0].set_title('Stock Price (Last 100 days)')
        axes[0, 0].legend()
        
        # Moving averages
        if 'MA_20' in df_features.columns:
            axes[0, 1].plot(
                df_features['Close'].values[-100:],
                label='Price', alpha=0.7
            )
            axes[0, 1].plot(
                df_features['MA_10'].values[-100:],
                label='MA-10', linestyle='--'
            )
            axes[0, 1].plot(
                df_features['MA_50'].values[-100:],
                label='MA-50', linestyle='--'
            )
          axes[0, 1].set_title('Moving Averages')
            axes[0, 1].legend()
        
        # RSI
        if 'RSI' in df_features.columns:
            axes[1, 0].plot(
                df_features['RSI'].values[-100:],
                color='purple'
            )
            axes[1, 0].axhline(
                y=70, color='r', linestyle='--', 
                label='Overbought'
            )
            axes[1, 0].axhline(
                y=30, color='g', linestyle='--',
                label='Oversold'
            )
            axes[1, 0].set_title('RSI Indicator')
            axes[1, 0].legend()
        
        # Model comparison
        model_names = list(results.keys())
        r2_scores = [results[m]['R2'] for m in model_names]
        colors = ['#2ecc71' if r == max(r2_scores) 
                  else '#3498db' for r in r2_scores]
        
        axes[1, 1].bar(model_names, r2_scores, color=colors)
        axes[1, 1].set_title('Model Comparison (R² Score)')
        axes[1, 1].set_ylabel('R² Score')
        
        plt.tight_layout()
        plt.savefig('stock_analysis.png', dpi=150)
        plt.show()
        
        print("Chart saved as stock_analysis.png")
      
        if __name__ == '__main__':
            predictor = StockPredictor()
    
    # Load data
    print(" Loading stock data...")
    df = predictor.load_data('AAPL', period='2y')
    print(f"   Loaded {len(df)} days of data")
    
    # Train
    results = predictor.train_and_evaluate(df)
    
    # Predict next day
    print("\n" + "=" * 60)
    print(" NEXT DAY PREDICTION")
    print("=" * 60)
    pred = predictor.predict_next_day(df)
    print(f"   Current Price:  ${pred['current_price']}")
    print(f"   Predicted:      ${pred['predicted_price']}")
    print(f"   Expected:       {pred['direction']} "
          f"({pred['expected_change_pct']}%)")
    predictor.visualize(df, results)

    
            