import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import tkinter as tk
from tkinter import messagebox



# 加载数据
df = pd.read_csv("diabetes.csv")

# 数据清洗
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols] = df[cols].replace(0, np.nan)
df[cols] = df[cols].fillna(df[cols].median())

# 特征和标签
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 初始化优化后的模型
models = {
    "逻辑回归": LogisticRegression(
        max_iter=1000, 
        penalty='l2', 
        C=0.5, 
        solver='liblinear',
        random_state=42
    ),
    "随机森林": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        class_weight='balanced',
        random_state=42
    ),
    "支持向量机": SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,
        random_state=42
    )
}

# 训练模型并评估
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} 测试集准确率: {acc:.2f}")
    print(classification_report(y_test, y_pred))

# ------------------- GUI部分 -------------------
features = [
    ("怀孕次数", "Pregnancies", (0, 20)),
    ("血糖浓度", "Glucose", (50, 300)),
    ("血压", "BloodPressure", (20, 150)),
    ("肱三头肌皮肤褶皱厚度", "SkinThickness", (5, 100)),
    ("两个小时血清胰岛素", "Insulin", (10, 300)),
    ("体质指数", "BMI", (10, 50)),
    ("疾病血统指数", "DiabetesPedigreeFunction", (0.0, 2.5)),
    ("年龄", "Age", (20, 100))
]

class DiabetesPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("糖尿病预测系统")
        self.root.geometry("450x600")
        self.root.resizable(False, False)
        
        self.entries = {}
        self.setup_ui()
    
    def setup_ui(self):
        # 输入框
        for i, (label_cn, key, (min_val, max_val)) in enumerate(features):
            frame = tk.Frame(self.root)
            frame.grid(row=i, column=0, padx=10, pady=5, sticky='ew')
            
            label = tk.Label(frame, text=label_cn, width=20, anchor='e')
            label.pack(side='left')
            
            entry = tk.Entry(frame, width=15)
            entry.pack(side='left')
            self.entries[key] = (entry, min_val, max_val)
            
            unit = tk.Label(frame, text=f"[{min_val}-{max_val}]", fg='gray')
            unit.pack(side='left', padx=5)
        
        # 预测按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.grid(row=len(features), column=0, pady=15)
        
        tk.Button(
            btn_frame, 
            text="开始预测", 
            command=self.predict_disease,
            bg="#E3E4E3",
            fg="black",
            font=("Arial", 11)
        ).pack(pady=10)
        
        # 结果输出框
        self.result_text = tk.Text(
            self.root, 
            height=12, 
            width=50,
            font=("Courier", 10),
            wrap=tk.WORD
        )
        self.result_text.grid(row=len(features)+1, column=0, padx=10)
        
        # 配置结果颜色标签
        self.result_text.tag_config("high_risk", foreground="red")
        self.result_text.tag_config("low_risk", foreground="green")
    
    def validate_inputs(self):
        for key, (entry, min_val, max_val) in self.entries.items():
            value = entry.get()
            if not value:
                return False, f"请输入所有特征值！"
            try:
                num = float(value)
                if not (min_val <= num <= max_val):
                    return False, f"{key} 超出范围 [{min_val}-{max_val}]"
            except ValueError:
                return False, f"请输入有效的数字: {key}"
        return True, ""
    
    def predict_disease(self):
        is_valid, error_msg = self.validate_inputs()
        if not is_valid:
            messagebox.showerror("输入错误", error_msg)
            return
        
        try:
            input_data = [float(self.entries[key][0].get()) for key in X.columns]
            input_df = pd.DataFrame([input_data], columns=X.columns)
            input_scaled = scaler.transform(input_df)
            
            self.result_text.delete('1.0', tk.END)
            self.result_text.insert(tk.END, "【诊断结果】\n" + "\n\n")
            
            for name, model in models.items():
                pred = model.predict(input_scaled)[0]
                prob = model.predict_proba(input_scaled)[0][1]
                
                line = f"{name.ljust(5)}: {'患病'.ljust(6) if pred==1 else '未患病'.ljust(6)} "
                line += f"| 风险概率: {prob:.1%}\n"
                
                self.result_text.insert(tk.END, line)
                if prob > 0.7:
                    self.result_text.tag_add("high_risk", f"end-2l", "end-1c")
                elif prob < 0.3:
                    self.result_text.tag_add("low_risk", f"end-2l", "end-1c")
                
        except Exception as e:
            messagebox.showerror("错误", f"预测时发生异常: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = DiabetesPredictorApp(root)
    root.mainloop()
    