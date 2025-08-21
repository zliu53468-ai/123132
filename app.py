from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime, timedelta
import random
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import lightgbm as lgb

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# 全局變數
ml_model = None
ml_label_encoder = None
scaler = None
MODEL_FILE_MODEL = 'baccarat_ml_model_optimized.joblib'
MODEL_FILE_ENCODER = 'baccarat_ml_label_encoder.joblib'
MODEL_FILE_SCALER = 'baccarat_scaler.joblib'
LOOK_BACK = 8  # 優化的時間步長

# 全局歷史記錄
game_history_backend = []

# --- 優化的特徵工程函數 ---
def encode_result_simple(result):
    """簡化的結果編碼"""
    encoding = {'B': 0, 'P': 1, 'T': 2}
    return encoding.get(result, 2)

def decode_result_simple(code):
    """解碼結果"""
    decoding = {0: 'B', 1: 'P', 2: 'T'}
    return decoding.get(code, 'T')

def calculate_basic_features(history):
    """計算基礎特徵 - 快速高效"""
    if len(history) < 5:
        return [0.5, 0.5, 0.0, 0.0, 0.0]
    
    recent = history[-10:] if len(history) >= 10 else history
    
    # 基礎統計
    bank_count = recent.count('B')
    player_count = recent.count('P')
    tie_count = recent.count('T')
    total = len(recent)
    
    bank_ratio = bank_count / total if total > 0 else 0.5
    player_ratio = player_count / total if total > 0 else 0.5
    tie_ratio = tie_count / total if total > 0 else 0.0
    
    # 當前趨勢
    last_5 = recent[-5:] if len(recent) >= 5 else recent
    trend = 0
    if len(last_5) > 1:
        bank_last_5 = last_5.count('B')
        player_last_5 = last_5.count('P')
        trend = (bank_last_5 - player_last_5) / len(last_5)
    
    # 連勝狀態
    current_streak = 1
    current_result = recent[-1] if recent else 'B'
    for i in range(2, min(6, len(recent) + 1)):
        if recent[-i] == current_result:
            current_streak += 1
        else:
            break
    
    streak_strength = min(1.0, current_streak / 5.0)
    
    return [bank_ratio, player_ratio, tie_ratio, trend, streak_strength]

def calculate_pattern_features(history):
    """計算模式特徵"""
    if len(history) < 3:
        return [0.5, 0.5, 0.0]
    
    recent = history[-8:]
    
    # 交替模式檢測
    alternations = 0
    for i in range(len(recent) - 1):
        if recent[i] != recent[i + 1]:
            alternations += 1
    
    alternation_ratio = alternations / (len(recent) - 1) if len(recent) > 1 else 0.5
    
    # 莊家優勢
    bank_advantage = 0.506 if len(history) > 20 else 0.5
    
    # 和局頻率
    tie_frequency = history.count('T') / len(history) if len(history) > 0 else 0.0
    
    return [alternation_ratio, bank_advantage, tie_frequency]

def calculate_recent_momentum(history):
    """計算近期動量"""
    if len(history) < 3:
        return [0.0, 0.0, 0.0]
    
    recent = history[-6:]
    encoded = [encode_result_simple(r) for r in recent]
    
    # 簡單動量計算
    momentum = 0.0
    if len(encoded) >= 2:
        momentum = encoded[-1] - encoded[-2]
    
    # 移動平均
    moving_avg = np.mean(encoded) if encoded else 0.0
    
    # 波動率
    volatility = np.std(encoded) if len(encoded) > 1 else 0.0
    
    return [momentum, moving_avg, volatility]

def prepare_features(history):
    """準備所有特徵"""
    basic_features = calculate_basic_features(history)
    pattern_features = calculate_pattern_features(history)
    momentum_features = calculate_recent_momentum(history)
    
    return basic_features + pattern_features + momentum_features

# --- 模型管理 ---
def build_optimized_model(input_dim, num_classes):
    """建立優化的輕量級模型"""
    # 使用 LightGBM - 速度快，性能好
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        num_leaves=31,
        random_state=42,
        class_weight='balanced'
    )
    return model

def train_and_save_model(history_data):
    """訓練並保存模型"""
    global ml_model, ml_label_encoder, scaler
    
    min_required_history = 30
    if len(history_data) < min_required_history:
        return False, f"訓練數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_required_history}。"
    
    try:
        # 準備特徵和標籤
        X = []
        y = []
        
        for i in range(LOOK_BACK, len(history_data)):
            current_history = history_data[:i]
            features = prepare_features(current_history)
            X.append(features)
            y.append(encode_result_simple(history_data[i]))
        
        X = np.array(X)
        y = np.array(y)
        
        if len(np.unique(y)) < 2:
            return False, "訓練數據中不同類別太少，無法有效訓練。"
        
        # 數據標準化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 劃分訓練測試集
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 建立和訓練模型
        model = build_optimized_model(X_train.shape[1], len(np.unique(y)))
        model.fit(X_train, y_train)
        
        # 評估模型
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"模型訓練完成，測試集準確率: {accuracy:.3f}")
        
        # 保存模型
        joblib.dump(model, MODEL_FILE_MODEL)
        joblib.dump(scaler, MODEL_FILE_SCALER)
        
        ml_model = model
        return True, f"模型已成功訓練，準確率: {accuracy:.3f}"
        
    except Exception as e:
        return False, f"訓練過程中發生錯誤: {str(e)}"

def load_ml_model():
    """載入模型"""
    global ml_model, scaler
    
    try:
        if (os.path.exists(MODEL_FILE_MODEL) and 
            os.path.exists(MODEL_FILE_SCALER)):
            
            ml_model = joblib.load(MODEL_FILE_MODEL)
            scaler = joblib.load(MODEL_FILE_SCALER)
            print("優化模型和標準化器已成功載入。")
            return True
        else:
            print("未找到模型檔案，需要進行訓練。")
            return False
            
    except Exception as e:
        print(f"載入模型時發生錯誤: {e}")
        return False

# --- 預測邏輯 ---
def predict_next_outcome(history_data):
    """預測下一個結果"""
    if ml_model is None or scaler is None:
        return "模型尚未準備好，請先訓練模型。"
    
    min_predict_history = 20
    if len(history_data) < min_predict_history:
        return f"歷史數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_predict_history} 筆。"
    
    try:
        # 準備特徵
        features = prepare_features(history_data)
        features_scaled = scaler.transform([features])
        
        # 進行預測
        probabilities = ml_model.predict_proba(features_scaled)[0]
        predicted_index = np.argmax(probabilities)
        predicted_outcome = decode_result_simple(predicted_index)
        
        # 獲取機率
        outcome_probabilities = {
            'B': float(probabilities[0]),
            'P': float(probabilities[1]),
            'T': float(probabilities[2]) if len(probabilities) > 2 else 0.0
        }
        
        return {
            "prediction": predicted_outcome,
            "probabilities": outcome_probabilities,
            "confidence": float(probabilities[predicted_index])
        }
        
    except Exception as e:
        print(f"預測過程中發生錯誤: {e}")
        return f"預測錯誤: {str(e)}"

# --- Flask 路由 ---
@app.before_first_request
def initialize_app():
    """應用初始化"""
    print("初始化百家樂預測系統...")
    if not load_ml_model():
        print("系統就緒，等待訓練數據。")

@app.route('/')
def home():
    return jsonify({
        "message": "優化版百家樂預測 API",
        "status": "運行中",
        "model_loaded": ml_model is not None,
        "features": "輕量級快速預測"
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "請提供 JSON 數據"}), 400
            
        history = data.get('history', [])
        history = [h.upper() for h in history if h.upper() in ['B', 'P', 'T']]
        
        if len(history) < 20:
            return jsonify({
                "warning": "數據不足，使用基礎統計預測",
                "prediction": "B" if random.random() < 0.506 else "P",
                "confidence": 0.5,
                "probabilities": {"B": 0.506, "P": 0.494, "T": 0.0}
            })
        
        result = predict_next_outcome(history)
        
        if isinstance(result, str):
            return jsonify({"error": result}), 400
            
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"預測錯誤: {str(e)}"}), 500

@app.route('/train', methods=['POST'])
def train_model_endpoint():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "請提供 JSON 數據"}), 400
            
        history = data.get('history', [])
        history = [h.upper() for h in history if h.upper() in ['B', 'P', 'T']]
        
        success, message = train_and_save_model(history)
        
        if success:
            return jsonify({"message": message, "status": "success"})
        else:
            return jsonify({"error": message}), 400
            
    except Exception as e:
        return jsonify({"error": f"訓練錯誤: {str(e)}"}), 500

@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
def handle_history_api():
    global game_history_backend
    
    try:
        if request.method == 'POST':
            data = request.get_json()
            if data and isinstance(data, list):
                game_history_backend = [h.upper() for h in data if h.upper() in ['B', 'P', 'T']]
                return jsonify({"message": f"已保存 {len(game_history_backend)} 筆記錄"})
            
        elif request.method == 'GET':
            return jsonify(game_history_backend)
            
        elif request.method == 'DELETE':
            game_history_backend = []
            return jsonify({"message": "歷史記錄已清除"})
            
        return jsonify({"error": "無效請求"}), 400
        
    except Exception as e:
        return jsonify({"error": f"處理錯誤: {str(e)}"}), 500

@app.route('/status')
def status():
    return jsonify({
        "model_loaded": ml_model is not None,
        "history_records": len(game_history_backend),
        "system_status": "正常"
    })

@app.route('/quick_stats')
def quick_stats():
    """快速統計分析"""
    if not game_history_backend:
        return jsonify({"error": "無歷史數據"})
    
    total = len(game_history_backend)
    bank_count = game_history_backend.count('B')
    player_count = game_history_backend.count('P')
    tie_count = game_history_backend.count('T')
    
    return jsonify({
        "total_games": total,
        "banker_wins": bank_count,
        "player_wins": player_count,
        "ties": tie_count,
        "banker_rate": bank_count / total,
        "player_rate": player_count / total,
        "tie_rate": tie_count / total
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)