import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings

# 忽略不必要的警告，確保終端機輸出乾淨
warnings.filterwarnings('ignore')

def main():
    print("=== 1. 專案目標與資料蒐集 ===")
    ticker = "^GSPC"
    print(f"開始從 yfinance 獲取 {ticker} (S&P 500) 歷史資料...")
    
    # 使用 yf.Ticker().history 來獲取資料，確保欄位不會產生複雜的多層次索引 (MultiIndex)
    sp500 = yf.Ticker(ticker)
    
    # 抓取 2021-01-01 到 2025-12-31 的資料
    # 注意：yfinance 的 end 參數是不包含該日 (exclusive)，因此我們將結束日設為 2026-01-01 以確保抓到 2025-12-31 的資料
    df = sp500.history(start="2021-01-01", end="2026-01-01")
    
    # yfinance 回傳的索引通常包含時區 (Timezone) 資訊，為了後續切分時間時能正確比對字串或 datetime，必須移除時區。
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
        
    # 我們只需要 Open, High, Low, Close, Volume 這五個基本欄位
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    print(f"資料獲取完成，總筆數: {len(df)}")


    print("\n=== 2. 資料前處理與特徵工程 ===")
    # 檢查並處理前期的缺失值 (例如國定假日造成的斷點)，採用前向填補 (Forward fill)
    df = df.ffill()

    # 定義目標變數 (y)：我們想要預測當天的收盤價 (Close)
    y = df['Close']
    
    # 建構基礎特徵 DataFrame
    df_features = df.copy()

    # === 特徵工程 (Feature Engineering) ===
    # A. 歷史落後特徵 (Lag 1, 3, 5): 讓模型能學習近期的價格動能
    df_features['Lag_1'] = df_features['Close'].shift(1)
    df_features['Lag_3'] = df_features['Close'].shift(3)
    df_features['Lag_5'] = df_features['Close'].shift(5)

    # B. 移動平均線 (SMA 5, SMA 20): 提供短、中期的趨勢支撐/壓力認知
    df_features['SMA_5'] = df_features['Close'].rolling(window=5).mean()
    df_features['SMA_20'] = df_features['Close'].rolling(window=20).mean()

    # === 【關鍵安全防護：嚴格避免 Look-ahead Bias】 ===
    # 為了預測第 T 天的收盤價，我們絕對不能使用 T 日當天的 Open, High, Low, Close, Volume。
    # 所以所有要輸入給模型的特徵，都必須強制向後平移(shift) 1 天，確保皆來自 T-1 (含)以前的資訊。
    features_to_use = ['Open', 'High', 'Low', 'Close', 'Volume', 'Lag_1', 'Lag_3', 'Lag_5', 'SMA_5', 'SMA_20']
    df_features_shifted = df_features[features_to_use].shift(1)

    # 將 Target (目標變數 y) 與向後平移的特徵統整在一起，並刪除因為 shift 或 rolling 產生 NaN 的初期資料列
    df_model = pd.concat([df_features_shifted, y.rename('Target_Close')], axis=1)
    df_model = df_model.dropna()

    # 從清理完成的資料重新分離出特徵矩陣 X 與目標向量 y
    X = df_model[features_to_use]
    y = df_model['Target_Close']
    print(f"特徵工程完成，排除 NaN 後的有效樣本總數: {len(X)}")


    print("\n=== 3. 訓練集與測試集切分 (時間序列切分，不洗牌) ===")
    # 依照實作計畫，嚴格遵照時間序切分資料，禁止隨機打亂資料以避免未來資訊外洩入訓練階段
    # 訓練集：2021-01-01 到 2024-12-31
    # 測試集：  2025-01-01 到 2025-12-31
    train_mask = X.index <= pd.to_datetime('2024-12-31')
    test_mask = (X.index >= pd.to_datetime('2025-01-01')) & (X.index <= pd.to_datetime('2025-12-31'))

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    print(f" -> 訓練集樣本數: {len(X_train)}  (期間: {X_train.index.min().date()} 到 {X_train.index.max().date()})")
    print(f" -> 測試集樣本數: {len(X_test)}  (期間: {X_test.index.min().date()} 到 {X_test.index.max().date()})")

    if len(X_test) == 0:
        print("\n【終止流程】測試集樣本數為 0。請確認您執行時的系統日期是否已到達或超過 2025 年。")
        return

    # 對特徵進行標準化縮放。
    # 防範資料外洩：只在訓練集上執行 `fit_transform`，而在測試集上僅執行 `transform`
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)


    print("\n=== 4. XGBoost 與 Random Forest 的建模與訓練 ===")
    print("正在訓練 Random Forest 迴歸模型 (Baseline)...")
    # 定義並訓練 Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train_scaled, y_train)

    print("正在訓練 XGBoost 迴歸模型...")
    # 定義並訓練 XGBoost
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=42)
    xgb_model.fit(X_train_scaled, y_train)


    print("\n=== 5. 評估模型 (Mean Squared Error, MSE) ===")
    # 對測試集進行預測
    rf_preds = rf_model.predict(X_test_scaled)
    xgb_preds = xgb_model.predict(X_test_scaled)

    # 計算預測誤差 (MSE)
    rf_mse = mean_squared_error(y_test, rf_preds)
    xgb_mse = mean_squared_error(y_test, xgb_preds)

    print(f" -> Random Forest 測試集 MSE: {rf_mse:,.2f}")
    print(f" -> XGBoost       測試集 MSE: {xgb_mse:,.2f}")


    print("\n=== 6. 繪製預測與真實價格比較走勢圖 ===")
    plt.figure(figsize=(14, 7))
    
    test_dates = y_test.index
    
    # 繪製真實價格 (黑實線)
    plt.plot(test_dates, y_test.values, label='True Close Price', color='black', linewidth=2)
    
    # 繪製 Random Forest 預測結果 (藍色透明線)
    plt.plot(test_dates, rf_preds, label=f'Random Forest (MSE: {rf_mse:,.2f})', color='blue', alpha=0.7)
    
    # 繪製 XGBoost 預測結果 (紅色透明線)
    plt.plot(test_dates, xgb_preds, label=f'XGBoost (MSE: {xgb_mse:,.2f})', color='red', alpha=0.7)

    # 設定圖表排版細節
    plt.title('S&P 500 Close Price Prediction: XGBoost vs Random Forest (2025 Test Set)', fontsize=14, pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Close Price (USD)', fontsize=12)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)

    # 調整佈局以免標籤被裁切
    plt.tight_layout()
    
    # 儲存圖片至本地資料夾
    output_img_path = 'sp500_prediction_results.png'
    plt.savefig(output_img_path, dpi=300)
    print(f"圖表繪製完成！視覺化結果已匯出儲存為 '{output_img_path}'")
    
    # 在終端機/Notebook 環境下顯示這張圖片
    plt.show()

if __name__ == "__main__":
    main()
