"""
本地GUI应用 - 信用卡欺诈检测系统
使用tkinter创建桌面界面
"""
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import pandas as pd
import numpy as np
from model import FraudDetectionModel, XGBOOST_AVAILABLE, LIGHTGBM_AVAILABLE
from data_preprocessing import DataPreprocessor
import joblib
import os

class FraudDetectionGUI:
    """信用卡欺诈检测GUI应用"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("信用卡欺诈检测系统")
        self.root.geometry("800x700")
        self.root.resizable(True, True)
        
        # 模型和预处理器
        self.model = None
        self.preprocessor = None
        self.current_model_type = 'random_forest'
        
        # 创建界面
        self.create_widgets()
        
        # 尝试加载模型
        self.load_model()
    
    def create_widgets(self):
        """创建界面组件"""
        # 主标题
        title_frame = tk.Frame(self.root, bg="#2c3e50", pady=10)
        title_frame.pack(fill=tk.X)
        
        title_label = tk.Label(
            title_frame,
            text="🔒 信用卡欺诈检测系统",
            font=("Arial", 20, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        title_label.pack()
        
        # 创建主容器（使用Canvas和Scrollbar实现滚动）
        canvas = tk.Canvas(self.root)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # 输入区域
        input_frame = ttk.LabelFrame(scrollable_frame, text="交易信息输入", padding=10)
        input_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 存储输入框的字典
        self.entry_vars = {}
        
        # 创建输入字段
        fields = (
            [("Time", "时间")] +
            [(f"V{i}", f"V{i}") for i in range(1, 29)] +
            [("Amount", "交易金额")]
        )
        
        # 使用网格布局，两列
        row = 0
        col = 0
        for field_name, field_label in fields:
            frame = ttk.Frame(input_frame)
            frame.grid(row=row, column=col, padx=5, pady=5, sticky="ew")
            
            label = ttk.Label(frame, text=f"{field_label}:", width=12)
            label.pack(side=tk.LEFT, padx=5)
            
            var = tk.StringVar()
            entry = ttk.Entry(frame, textvariable=var, width=15)
            entry.pack(side=tk.LEFT, padx=5)
            
            self.entry_vars[field_name] = var
            
            col += 1
            if col >= 2:
                col = 0
                row += 1
        
        # 配置列权重
        input_frame.columnconfigure(0, weight=1)
        input_frame.columnconfigure(1, weight=1)
        
        # 原始数据导入区域
        dataset_frame = ttk.LabelFrame(scrollable_frame, text="原始数据导入 (creditcard.csv)", padding=10)
        dataset_frame.pack(fill=tk.X, padx=10, pady=(10, 0))

        self.dataset_path_var = tk.StringVar(value=r"c:\credit_card_fraud_detection\sample_data\creditcard.csv")
        self.dataset_df_cache = None
        self._fraud_indices = []
        self._normal_indices = []
        self._fraud_ptr = 0
        self._normal_ptr = 0
        ttk.Label(dataset_frame, text="数据文件:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        dataset_entry = ttk.Entry(dataset_frame, textvariable=self.dataset_path_var, width=40)
        dataset_entry.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

        browse_btn = ttk.Button(dataset_frame, text="浏览...", command=self.browse_dataset)
        browse_btn.grid(row=0, column=2, padx=5, pady=5)

        self.dataset_row_var = tk.StringVar(value="0")
        ttk.Label(dataset_frame, text="行号:").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        row_entry = ttk.Entry(dataset_frame, textvariable=self.dataset_row_var, width=10)
        row_entry.grid(row=1, column=1, padx=5, pady=5, sticky="w")

        load_row_btn = ttk.Button(dataset_frame, text="填充该行数据", command=self.load_from_dataset)
        load_row_btn.grid(row=1, column=2, padx=5, pady=5)
        dataset_frame.columnconfigure(1, weight=1)

        btns_frame = ttk.Frame(dataset_frame)
        btns_frame.grid(row=2, column=0, columnspan=3, sticky="w", padx=5, pady=5)
        ttk.Button(btns_frame, text="选择下一条欺诈样本", command=self.select_next_fraud).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns_frame, text="选择下一条正常样本", command=self.select_next_normal).pack(side=tk.LEFT, padx=5)

        # 模型选择区域
        model_frame = ttk.LabelFrame(scrollable_frame, text="模型选择", padding=10)
        model_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(model_frame, text="当前模型类型:").pack(side=tk.LEFT, padx=5)
        self.model_type_var = tk.StringVar(value="random_forest")
        model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_type_var,
            values=[
                "random_forest",
                "logistic_regression",
                "gradient_boosting",
                "xgboost",
                "lightgbm",
                "svm",
                "neural_network",
                "voting",
                "stacking"
            ],
            state="readonly",
            width=20
        )
        model_combo.pack(side=tk.LEFT, padx=5)
        model_combo.bind("<<ComboboxSelected>>", self.on_model_change)
        
        self.model_info_label = ttk.Label(
            model_frame,
            text="(默认: random_forest)",
            foreground="gray"
        )
        self.model_info_label.pack(side=tk.LEFT, padx=10)
        
        # 按钮区域
        button_frame = ttk.Frame(scrollable_frame)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.predict_btn = ttk.Button(
            button_frame,
            text="开始检测",
            command=self.predict,
            style="Accent.TButton"
        )
        self.predict_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_btn = ttk.Button(
            button_frame,
            text="清空输入",
            command=self.clear_inputs
        )
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        self.load_model_btn = ttk.Button(
            button_frame,
            text="重新加载模型",
            command=self.load_model
        )
        self.load_model_btn.pack(side=tk.LEFT, padx=5)
        
        self.visualize_btn = ttk.Button(
            button_frame,
            text="可视化数据",
            command=self.show_visualizations
        )
        self.visualize_btn.pack(side=tk.LEFT, padx=5)
        
        # 结果显示区域
        result_frame = ttk.LabelFrame(scrollable_frame, text="检测结果", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.result_text = scrolledtext.ScrolledText(
            result_frame,
            height=10,
            wrap=tk.WORD,
            font=("Arial", 11)
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # 状态栏
        self.status_label = ttk.Label(
            self.root,
            text="就绪",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        # 打包canvas和scrollbar
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 绑定鼠标滚轮
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
    
    def on_model_change(self, event=None):
        """当模型类型改变时"""
        new_model_type = self.model_type_var.get()
        if new_model_type != self.current_model_type:
            self.current_model_type = new_model_type
            self.status_label.config(text=f"模型类型已更改为: {new_model_type}，请重新加载模型")
    
    def load_model(self):
        """加载模型和预处理器"""
        try:
            model_path = 'models/fraud_detection_model.pkl'
            preprocessor_path = 'models/preprocessor.pkl'
            
            if not os.path.exists(model_path):
                self.status_label.config(text="错误: 模型文件不存在，请先训练模型")
                messagebox.showerror(
                    "错误",
                    "模型文件不存在！\n请先运行 train.py 训练模型。\n\n"
                    "示例命令:\n"
                    "  python train.py --model random_forest\n"
                    "  python train.py --compare-models  # 比较多个模型"
                )
                return False
            
            if not os.path.exists(preprocessor_path):
                self.status_label.config(text="错误: 预处理器文件不存在")
                messagebox.showerror(
                    "错误",
                    "预处理器文件不存在！\n请先运行 train.py 训练模型。"
                )
                return False
            
            # 注意：加载的模型类型可能与选择的类型不同
            # 实际应用中，应该根据保存的模型类型来加载
            # 这里为了简化，直接加载保存的模型
            self.model = FraudDetectionModel()
            self.model.load(model_path)
            self.preprocessor = joblib.load(preprocessor_path)
            
            # 更新模型类型显示
            if hasattr(self.model, 'model_type'):
                self.model_type_var.set(self.model.model_type)
                self.current_model_type = self.model.model_type
            
            self.status_label.config(text=f"模型加载成功 (类型: {self.current_model_type})")
            messagebox.showinfo("欢迎", f"欢迎使用信用卡欺诈监测系统！\n计科二班 张家赫220162402052")
            return True
            
        except Exception as e:
            self.status_label.config(text=f"加载模型失败: {str(e)}")
            messagebox.showerror("错误", f"加载模型失败:\n{str(e)}")
            return False
    
    def clear_inputs(self):
        """清空所有输入"""
        for var in self.entry_vars.values():
            var.set("")
        self.result_text.delete(1.0, tk.END)
        self.status_label.config(text="输入已清空")
    
    def validate_inputs(self):
        """验证输入"""
        for field_name, var in self.entry_vars.items():
            value = var.get().strip()
            if not value:
                messagebox.showerror("输入错误", f"请填写 {field_name} 字段")
                return False
            try:
                float(value)
            except ValueError:
                messagebox.showerror("输入错误", f"{field_name} 必须是数字")
                return False
        return True
    
    def predict(self):
        """执行预测"""
        if self.model is None or self.preprocessor is None:
            messagebox.showerror("错误", "模型未加载，请先加载模型")
            return
        
        if not self.validate_inputs():
            return
        
        try:
            self.status_label.config(text="正在检测...")
            self.root.update()
            
            # 收集输入数据
            data = {}
            for field_name, var in self.entry_vars.items():
                data[field_name] = float(var.get())
            
            # 转换为DataFrame
            df = pd.DataFrame([data])
            
            # 确保列顺序与训练一致: Time, V1..V28, Amount
            required_fields = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            df = df[required_fields]
            
            # 预处理
            X_scaled = self.preprocessor.scaler.transform(df)
            
            # 预测
            prediction = self.model.predict(X_scaled)[0]
            probability = self.model.predict_proba(X_scaled)[0]
            import numpy as np
            p = np.asarray(probability, dtype=float).ravel()
            if p.size == 2:
                import numpy as _np
                if (not _np.isfinite(p).all()) or (_np.any(p < 0) or _np.any(p > 1)) or (not _np.isclose(p.sum(), 1.0, atol=1e-6)):
                    p = _np.exp(p - _np.max(p))
                    s = p.sum()
                    p = (p / s) if s != 0 else _np.array([0.5, 0.5])
            else:
                try:
                    score = float(p[0])
                except Exception:
                    score = 0.0
                fraud = 1 / (1 + np.exp(-score))
                p = np.array([1 - fraud, fraud])
            probability = p

            if getattr(self.model, 'last_eval_', None) is None and self.preprocessor is not None:
                try:
                    df_eval = self.preprocessor.load_data(None)
                    if len(df_eval) > 5000:
                        df_eval = df_eval.sample(5000, random_state=42)
                    X_eval, y_eval = self.preprocessor.preprocess(df_eval, handle_imbalance=True)
                    X_tr, X_te, y_tr, y_te = self.preprocessor.split_data(X_eval, y_eval)
                    _ = self.model.evaluate(X_te, y_te, X_tr, y_tr)
                except Exception:
                    pass
            
            # 确定风险等级
            fraud_prob = probability[1]
            if fraud_prob > 0.7:
                risk_level = "高风险"
            elif fraud_prob > 0.3:
                risk_level = "中风险"
            else:
                risk_level = "低风险"
            
            # 显示结果
            self.result_text.delete(1.0, tk.END)
            
            if prediction == 1:
                result_text = "⚠️ 检测到欺诈交易！\n\n"
                result_text += f"欺诈概率: {fraud_prob * 100:.2f}%\n"
                result_text += f"正常概率: {probability[0] * 100:.2f}%\n"
                result_text += f"风险等级: {risk_level}\n\n"
                if getattr(self.model, 'last_eval_', None):
                    lv = self.model.last_eval_
                    result_text += (
                        f"模型整体: Accuracy {lv['accuracy']*100:.2f}% | Precision {lv['precision']*100:.2f}% | "
                        f"Recall {lv['recall']*100:.2f}% | F1 {lv['f1_score']*100:.2f}% | AUC {lv['roc_auc']:.3f}\n\n"
                    )
                result_text += "建议: 立即拒绝此交易并进行进一步调查。"
                self.result_text.insert(1.0, result_text)
                self.result_text.tag_add("fraud", "1.0", "end")
                self.result_text.tag_config("fraud", foreground="red", font=("Arial", 11, "bold"))
            else:
                result_text = "✅ 正常交易\n\n"
                result_text += f"正常概率: {probability[0] * 100:.2f}%\n"
                result_text += f"欺诈概率: {fraud_prob * 100:.2f}%\n"
                result_text += f"风险等级: {risk_level}\n\n"
                if getattr(self.model, 'last_eval_', None):
                    lv = self.model.last_eval_
                    result_text += (
                        f"模型整体: Accuracy {lv['accuracy']*100:.2f}% | Precision {lv['precision']*100:.2f}% | "
                        f"Recall {lv['recall']*100:.2f}% | F1 {lv['f1_score']*100:.2f}% | AUC {lv['roc_auc']:.3f}\n\n"
                    )
                result_text += "此交易看起来是正常的。"
                self.result_text.insert(1.0, result_text)
                self.result_text.tag_add("normal", "1.0", "end")
                self.result_text.tag_config("normal", foreground="green", font=("Arial", 11, "bold"))
            
            self.status_label.config(text="检测完成")

        except Exception as e:
            self.status_label.config(text=f"检测失败: {str(e)}")
            messagebox.showerror("错误", f"检测过程中发生错误:\n{str(e)}")

    def show_visualizations(self):
        """后台线程生成并渲染可视化，避免UI阻塞"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib as mpl
            import seaborn as sns
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            import threading
            mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']
            mpl.rcParams['axes.unicode_minus'] = False
            sns.set_theme(style='whitegrid')
        except ImportError as e:
            messagebox.showerror("错误", f"缺少可视化依赖: {e}\n请先安装: pip install matplotlib seaborn pillow")
            return
        self.status_label.config(text="可视化正在生成...")
        try:
            self.visualize_btn.state(["disabled"]) if hasattr(self, 'visualize_btn') else None
        except Exception:
            pass
        viz_window = tk.Toplevel(self.root)
        viz_window.title("Model Visualizations")
        viz_window.geometry("900x700")
        notebook = ttk.Notebook(viz_window)
        notebook.pack(fill=tk.BOTH, expand=True)
        compare_frame = ttk.Frame(notebook)
        notebook.add(compare_frame, text="Comparison")
        controls = ttk.Frame(compare_frame)
        controls.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(controls, text="Model:").pack(side=tk.LEFT)
        model_options = ['random_forest','logistic_regression','gradient_boosting','svm','neural_network','voting','stacking']
        if XGBOOST_AVAILABLE:
            model_options.append('xgboost')
        if LIGHTGBM_AVAILABLE:
            model_options.append('lightgbm')
        self._viz_model_choice = tk.StringVar(value=(self.model.model_type if self.model else self.current_model_type))
        model_combo = ttk.Combobox(controls, values=model_options, textvariable=self._viz_model_choice, state="readonly", width=22)
        model_combo.pack(side=tk.LEFT, padx=6)
        gen_btn = ttk.Button(controls, text="Generate")
        gen_btn.pack(side=tk.LEFT, padx=8)
        cm_frame = ttk.Frame(notebook)
        notebook.add(cm_frame, text="Confusion Matrix")
        model_combo.bind("<<ComboboxSelected>>", lambda e: start_worker())
        def start_worker():
            selected_model = self._viz_model_choice.get().strip()
            if not selected_model:
                messagebox.showinfo("提示", "请选择模型")
                return
            self.status_label.config(text="可视化正在生成...")
            try:
                self.visualize_btn.state(["disabled"]) if hasattr(self, 'visualize_btn') else None
            except Exception:
                pass
            for w in compare_frame.winfo_children():
                if w is not controls:
                    try:
                        w.destroy()
                    except Exception:
                        pass
            for w in cm_frame.winfo_children():
                try:
                    w.destroy()
                except Exception:
                    pass
            loading_lbl = ttk.Label(compare_frame, text="Generating...")
            loading_lbl.pack(padx=10, pady=10, anchor="w")
            def worker():
                import pandas as pd, numpy as np
                from sklearn.metrics import precision_recall_curve
                try:
                    import numpy as _np
                    if self.model is None or self.preprocessor is None:
                        raise ValueError('请先加载模型并确保预处理器可用')
                    data = {}
                    for field_name, var in self.entry_vars.items():
                        value = var.get().strip()
                        if value == '':
                            raise ValueError('请输入完整的单行数据后再进行可视化')
                        data[field_name] = float(value)
                    df = pd.DataFrame([data])
                    required_fields = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
                    df = df[required_fields]
                    X_scaled = self.preprocessor.scaler.transform(df)
                    mt = self.model.model_type
                    mdl = self.model
                    proba_raw = mdl.predict_proba(X_scaled)
                    p = _np.asarray(proba_raw, dtype=float)
                    p = p.ravel() if p.ndim == 1 else (p[0] if p.ndim == 2 else p)
                    if p.size == 2:
                        if (not _np.isfinite(p).all()) or (_np.any(p < 0) or _np.any(p > 1)) or (not _np.isclose(p.sum(), 1.0, atol=1e-6)):
                            p = _np.exp(p - _np.max(p)); s = p.sum(); p = (p / s) if s != 0 else _np.array([0.5, 0.5])
                    else:
                        score = float(p[0]) if p.size >= 1 else 0.0
                        fraud = 1 / (1 + _np.exp(-score))
                        p = _np.array([1 - fraud, fraud])
                    x = X_scaled[0]
                    features = required_fields
                    contrib = None
                    if hasattr(mdl.model, 'coef_'):
                        c = mdl.model.coef_[0] if getattr(mdl.model.coef_, 'ndim', 1) == 2 else mdl.model.coef_
                        contrib = c * x
                    elif hasattr(mdl.model, 'feature_importances_'):
                        fi = _np.asarray(mdl.model.feature_importances_, dtype=float)
                        fi = fi[:len(features)]
                        contrib = fi * x
                    else:
                        contrib = x
                    k = min(10, len(features))
                    idx = _np.argsort(_np.abs(contrib))[-k:]
                    names = [features[i] for i in idx]
                    vals = contrib[idx]
                    zvals = x[idx]
                    fig_prob = plt.Figure(figsize=(5, 3.5)); ap = fig_prob.add_subplot(111)
                    ap.bar(['Normal','Fraud'], [p[0], p[1]], color=['#4CAF50','#E74C3C'])
                    ap.set_ylim(0, 1); ap.set_ylabel('Probability'); ap.set_title(f'Probabilities ({mt})')
                    for i,v in enumerate([p[0], p[1]]): ap.text(i, v+0.02, f'{v*100:.1f}%', ha='center', va='bottom')
                    fig_contrib = plt.Figure(figsize=(8, 5)); ac = fig_contrib.add_subplot(111)
                    colors = ['#E74C3C' if v>0 else '#3498DB' for v in vals]
                    ac.barh(names, vals, color=colors); ac.set_xlabel('Contribution'); ac.set_title('Top Feature Contributions')
                    ac.axvline(0, color='#888', linewidth=0.8); ac.invert_yaxis()
                    fig_vals = plt.Figure(figsize=(8, 4)); av = fig_vals.add_subplot(111)
                    av.bar(names, zvals, color='#7F8C8D'); av.set_ylabel('Scaled Value'); av.set_title('Feature Values (scaled)'); av.tick_params(axis='x', rotation=30)
                    def render():
                        try:
                            loading_lbl.destroy()
                            for w in compare_frame.winfo_children():
                                if w is not controls:
                                    try: w.destroy()
                                    except Exception: pass
                            canvas = tk.Canvas(compare_frame, highlightthickness=0)
                            scrollbar = ttk.Scrollbar(compare_frame, orient="vertical", command=canvas.yview)
                            inner = ttk.Frame(canvas)
                            inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
                            canvas.create_window((0, 0), window=inner, anchor="nw")
                            canvas.configure(yscrollcommand=scrollbar.set)
                            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                            canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta/120), 'units'))
                            frame_prob = ttk.LabelFrame(inner, text="Probabilities", padding=5); frame_prob.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
                            FigureCanvasTkAgg(fig_prob, master=frame_prob).draw(); FigureCanvasTkAgg(fig_prob, master=frame_prob).get_tk_widget().pack(fill=tk.BOTH, expand=True)
                            frame_contrib = ttk.LabelFrame(inner, text="Top Contributions", padding=5); frame_contrib.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
                            FigureCanvasTkAgg(fig_contrib, master=frame_contrib).draw(); FigureCanvasTkAgg(fig_contrib, master=frame_contrib).get_tk_widget().pack(fill=tk.BOTH, expand=True)
                            frame_vals = ttk.LabelFrame(inner, text="Feature Values", padding=5); frame_vals.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
                            FigureCanvasTkAgg(fig_vals, master=frame_vals).draw(); FigureCanvasTkAgg(fig_vals, master=frame_vals).get_tk_widget().pack(fill=tk.BOTH, expand=True)
                            for w in cm_frame.winfo_children():
                                try: w.destroy()
                                except Exception: pass
                            ttk.Label(cm_frame, text="Single-row visualization does not include confusion matrix").pack(padx=12, pady=12, anchor="w")
                            self.status_label.config(text="可视化生成完成")
                            try:
                                self.visualize_btn.state(["!disabled"]) if hasattr(self, 'visualize_btn') else None
                            except Exception:
                                pass
                        except Exception as e2:
                            messagebox.showerror("错误", f"渲染失败: {e2}")
                    self.root.after(0, render)
                except Exception as e:
                    self.root.after(0, lambda: messagebox.showerror("错误", f"生成可视化失败: {e}"))
                    self.root.after(0, lambda: self.status_label.config(text="生成失败"))
                    try:
                        self.root.after(0, lambda: self.visualize_btn.state(["!disabled"]))
                    except Exception:
                        pass
            threading.Thread(target=worker, daemon=True).start()
        gen_btn.config(command=start_worker)
        return

    def browse_dataset(self):
        """选择原始信用卡数据集文件"""
        file_path = filedialog.askopenfilename(
            title="选择信用卡数据集",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")]
        )
        if file_path:
            self.dataset_path_var.set(file_path)

    def load_from_dataset(self):
        """根据数据集行号填充输入"""
        path = self.dataset_path_var.get().strip()
        if not path:
            messagebox.showerror("错误", "请先填写数据文件路径")
            return
        if not os.path.exists(path):
            messagebox.showerror("错误", f"未找到数据文件:\n{path}")
            return

        row_str = self.dataset_row_var.get().strip()
        try:
            row_idx = int(row_str)
        except ValueError:
            messagebox.showerror("错误", "行号必须是整数")
            return
        if row_idx < 0:
            messagebox.showerror("错误", "行号不能为负数")
            return

        try:
            if self.dataset_df_cache is None or getattr(self.dataset_df_cache, '_path', None) != path:
                df = pd.read_csv(path)
                df._path = path
                self.dataset_df_cache = df
            else:
                df = self.dataset_df_cache
        except Exception as e:
            messagebox.showerror("错误", f"读取数据文件失败:\n{e}")
            return

        required_fields = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        required_fields = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        missing = [col for col in required_fields if col not in df.columns]
        if missing:
            messagebox.showerror("错误", f"数据文件缺少必要列: {missing}")
            return

        if row_idx >= len(df):
            messagebox.showerror("错误", f"行号超出范围，数据共有 {len(df)} 行")
            return

        row = df.iloc[row_idx]
        for field in required_fields:
            self.entry_vars[field].set(str(row[field]))

        self.status_label.config(text=f"已填充第 {row_idx} 行数据")

    def _ensure_indices(self):
        path = self.dataset_path_var.get().strip()
        if not path or not os.path.exists(path):
            return False
        try:
            if self.dataset_df_cache is None or getattr(self.dataset_df_cache, '_path', None) != path:
                df = pd.read_csv(path)
                df._path = path
                self.dataset_df_cache = df
            else:
                df = self.dataset_df_cache
        except Exception:
            return False
        if 'Class' in df.columns:
            self._fraud_indices = list(df.index[df['Class'] == 1])
            self._normal_indices = list(df.index[df['Class'] == 0])
            self._fraud_ptr = 0
            self._normal_ptr = 0
            return True
        return False

    def select_next_fraud(self):
        if not self._fraud_indices:
            if not self._ensure_indices():
                messagebox.showerror("错误", "无法定位欺诈样本：请确认数据包含Class列")
                return
        if not self._fraud_indices:
            messagebox.showinfo("提示", "数据集中没有标注为欺诈的样本")
            return
        idx = self._fraud_indices[self._fraud_ptr % len(self._fraud_indices)]
        self._fraud_ptr += 1
        self.dataset_row_var.set(str(idx))
        self.load_from_dataset()

    def select_next_normal(self):
        if not self._normal_indices:
            if not self._ensure_indices():
                messagebox.showerror("错误", "无法定位正常样本：请确认数据包含Class列")
                return
        if not self._normal_indices:
            messagebox.showinfo("提示", "数据集中没有标注为正常的样本")
            return
        idx = self._normal_indices[self._normal_ptr % len(self._normal_indices)]
        self._normal_ptr += 1
        self.dataset_row_var.set(str(idx))
        self.load_from_dataset()


def main():
    """主函数"""
    root = tk.Tk()
    app = FraudDetectionGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()

