# -*- coding: utf-8 -*-
"""
基于随机森林的重型叶片多阶振动响应预测模型 (Python版) - 全图形化输出版
修复：解决 R² 符号显示为方块的问题 (使用 LaTeX 语法 $R^2$)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 导入机器学习库
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

#yu


# ===========================
# 1. 配置区域
# ===========================
FILE_PATH = '重型叶片6阶振型.xlsx'
SHEET_NAME = 'Sheet1'

# === 特征列 (输入) ===
FEATURE_COLS = [
    '弦长b',
    '弯曲角θ/°',
    '叶高l',
    '最大挠度位置a',
    '最大厚度Cmax',
    '最大厚度位置e',
    '最大挠度f'
]

# === 目标列 (输出) ===
TARGET_COLS = [
    '1阶基频', '2阶基频', '3阶基频',
    '4阶基频', '5阶基频', '6阶基频'
]

# === 字体设置修复 ===
# 优先使用 Microsoft YaHei (对符号支持更好)，其次是 SimHei
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.style.use('ggplot')


def main():
    # ---------------------------
    # 2. 数据加载与清洗
    # ---------------------------
    if not os.path.exists(FILE_PATH):
        print(f"错误：找不到文件 '{FILE_PATH}'")
        return

    print(f"正在读取数据: {FILE_PATH} ...")
    df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)

    # 检查列是否存在
    missing = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        print(f"错误：Excel 表头缺少以下列: {missing}")
        return

    # 提取数据
    df_clean = df.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()
    X = df_clean[FEATURE_COLS].values
    y = df_clean[TARGET_COLS].values

    print(f"样本数: {len(X)}")

    # ---------------------------
    # 3. 预处理与分割
    # ---------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # ---------------------------
    # 4. 模型训练
    # ---------------------------
    print("正在训练随机森林模型...")
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    r2_scores = r2_score(y_test, test_pred, multioutput='raw_values')
    mae_scores = mean_absolute_error(y_test, test_pred, multioutput='raw_values')

    print("\n=== 预测完成 ===")
    for i, col in enumerate(TARGET_COLS):
        print(f"{col} -> R^2: {r2_scores[i]:.4f}, MAE: {mae_scores[i]:.4f}")

    # ---------------------------
    # 5. 全图形化输出 (已修复符号显示)
    # ---------------------------

    # === 图1: 预测效果对比 ===
    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 9))
    fig1.suptitle('各阶基频：真实值 vs 预测值 (测试集)', fontsize=16)
    axes1 = axes1.flatten()

    for i in range(6):
        ax = axes1[i]
        true_val = y_test[:, i]
        pred_val = test_pred[:, i]

        ax.scatter(true_val, pred_val, color='blue', s=80, alpha=0.7, label='样本')

        mn = min(true_val.min(), pred_val.min()) * 0.95
        mx = max(true_val.max(), pred_val.max()) * 1.05
        ax.plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='完美预测线')

        # 修改点1：使用 LaTeX 格式 $R^2$
        ax.set_title(f'{TARGET_COLS[i]}\n($R^2$={r2_scores[i]:.2f})')
        ax.set_xlabel('真实频率 (Hz)')
        ax.set_ylabel('预测频率 (Hz)')
        ax.legend()
        ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # === 图2: 模型精度指标 ===
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))

    # 修改点2：标题和轴标签使用 $R^2$
    ax2a.bar(TARGET_COLS, r2_scores, color='#4c72b0', alpha=0.8)
    ax2a.set_ylim(0, 1.1)
    ax2a.axhline(1.0, color='r', linestyle='--', alpha=0.5)
    ax2a.set_title('模型拟合优度 ($R^2$ Score)')
    ax2a.set_ylabel('$R^2$ (1.0为满分)')
    for i, v in enumerate(r2_scores):
        ax2a.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10)

    ax2b.bar(TARGET_COLS, mae_scores, color='#c44e52', alpha=0.8)
    ax2b.set_title('平均预测误差 (MAE)')
    ax2b.set_ylabel('误差值 (Hz)')
    for i, v in enumerate(mae_scores):
        ax2b.text(i, v + 0.5, f"{v:.1f}", ha='center', fontsize=10)

    plt.tight_layout()
    plt.show()

    # === 图3: 特征重要性 ===
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.barh(range(len(indices)), importances[indices], color='teal', align='center')
    ax3.set_yticks(range(len(indices)))
    ax3.set_yticklabels([FEATURE_COLS[i] for i in indices], fontsize=12)
    ax3.set_xlabel('相对重要性')
    ax3.set_title('各几何参数对振动频率的影响权重')

    for i, v in enumerate(importances[indices]):
        ax3.text(v + 0.005, i, f"{v:.3f}", va='center')

    plt.tight_layout()
    plt.show()

    # ---------------------------
    # 6. 保存模型
    # ---------------------------
    joblib.dump(model, 'blade_model_final.pkl')
    print("模型已保存为 'blade_model_final.pkl'")


if __name__ == '__main__':
    main()
