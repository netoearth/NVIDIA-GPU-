import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import subprocess
import threading
import time
import json
import os
from datetime import datetime, timedelta
from collections import deque
import warnings

# ========== 修复Matplotlib中文显示问题 ==========
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# 设置中文字体
def set_chinese_font():
    """配置Matplotlib使用中文字体"""
    try:
        # Windows系统常用中文字体路径
        font_paths = [
            'C:/Windows/Fonts/msyh.ttc',  # 微软雅黑
            'C:/Windows/Fonts/simhei.ttf',  # 黑体
            'C:/Windows/Fonts/simkai.ttf',  # 楷体
            'C:/Windows/Fonts/simsun.ttc',  # 宋体
            'C:/Windows/Fonts/msjh.ttc',   # 微軟正黑體
        ]
        
        # 尝试设置中文字体
        for font_path in font_paths:
            if os.path.exists(font_path):
                matplotlib.font_manager.fontManager.addfont(font_path)
                font_name = matplotlib.font_manager.FontProperties(fname=font_path).get_name()
                matplotlib.rcParams['font.sans-serif'] = [font_name]
                matplotlib.rcParams['axes.unicode_minus'] = False
                return font_name
        
        # 如果找不到系统字体，使用DejaVu Sans的备份方案
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        return "DejaVu Sans"
        
    except Exception as e:
        print(f"字体设置失败: {e}")
        # 设置回退字体
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        return "DejaVu Sans"

# 调用字体设置函数
current_font = set_chinese_font()
print(f"当前图表字体: {current_font}")

# 可选：禁用Matplotlib的字体警告
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
# ==============================================

try:
    from plyer import notification
    HAS_PLYER = True
except ImportError:
    HAS_PLYER = False
    print("提示：plyer库未安装，系统通知功能将不可用。")

import numpy as np

class EnhancedGPUMonitor:
    def __init__(self, root):
        self.root = root
        self.root.title("高级GPU监控器 v2.0")
        self.root.geometry("1200x700")
        
        # 配置文件路径
        self.config_file = "gpu_monitor_config.json"
        
        # 加载配置
        self.config = self.load_config()
        
        # 初始化数据存储
        self.history_length = 300  # 存储300个数据点
        self.gpu_data_history = {}
        self.active_gpus = []
        
        # 告警相关
        self.alarms = self.config.get("alarms", {
            "temperature": 80,
            "gpu_util": 95,
            "mem_util": 95,
            "memory_used": 14000
        })
        self.alarm_cooldown = {}
        self.alarm_cooldown_time = 60  # 告警冷却时间(秒)
        
        # Ollama相关配置
        self.ollama_keywords = self.config.get("ollama_keywords", ["ollama", "llama", "qwen", "deepseek"])
        
        # 设置刷新间隔
        self.refresh_interval = self.config.get("refresh_interval", 2000)
        
        # 创建GUI
        self.setup_ui()
        
        # 启动监控线程
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self.monitoring_loop, daemon=True)
        self.monitor_thread.start()
        
        # 设置关闭事件处理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def load_config(self):
        """加载配置文件"""
        default_config = {
            "alarms": {
                "temperature": 80,
                "gpu_util": 95,
                "mem_util": 95,
                "memory_used": 14000
            },
            "ollama_keywords": ["ollama", "llama", "qwen", "deepseek"],
            "refresh_interval": 2000,
            "theme": "clam"
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    # 合并配置，确保新版本有默认值
                    for key in default_config:
                        if key not in loaded:
                            loaded[key] = default_config[key]
                    return loaded
            except:
                return default_config
        return default_config

    def save_config(self):
        """保存配置到文件"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except:
            pass

    def setup_ui(self):
        """创建增强版GUI界面"""
        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 创建标签页控件
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 创建各个标签页
        self.create_monitor_tab()
        self.create_chart_tab()
        self.create_settings_tab()
        
        # 状态栏
        self.status_bar = ttk.Frame(self.root)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.status_label = ttk.Label(self.status_bar, text="状态: 正在初始化...")
        self.status_label.pack(side=tk.LEFT, padx=5)
        
        self.gpu_count_label = ttk.Label(self.status_bar, text="")
        self.gpu_count_label.pack(side=tk.LEFT, padx=20)
        
        self.time_label = ttk.Label(self.status_bar, text="")
        self.time_label.pack(side=tk.RIGHT, padx=5)
        
        # 更新状态栏时间
        self.update_time()

    def create_monitor_tab(self):
        """创建监控标签页"""
        self.monitor_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.monitor_tab, text="实时监控")
        
        # 创建左右两个主要区域
        left_panel = ttk.Frame(self.monitor_tab)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        right_panel = ttk.Frame(self.monitor_tab)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5, pady=5, expand=False)
        
        # 左侧：GPU指标面板
        self.gpu_frames = []
        gpu_container = ttk.LabelFrame(left_panel, text="GPU状态")
        gpu_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 使用Canvas实现滚动
        canvas = tk.Canvas(gpu_container)
        scrollbar = ttk.Scrollbar(gpu_container, orient="vertical", command=canvas.yview)
        self.gpu_scroll_frame = ttk.Frame(canvas)
        
        self.gpu_scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.gpu_scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 右侧：进程信息
        process_frame = ttk.LabelFrame(right_panel, text="进程信息")
        process_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 进程过滤器
        filter_frame = ttk.Frame(process_frame)
        filter_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(filter_frame, text="过滤:").pack(side=tk.LEFT)
        self.process_filter = tk.StringVar()
        self.process_filter.set("all")
        
        ttk.Radiobutton(filter_frame, text="全部", variable=self.process_filter, 
                       value="all", command=self.update_process_display).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(filter_frame, text="仅Ollama", variable=self.process_filter, 
                       value="ollama", command=self.update_process_display).pack(side=tk.LEFT, padx=5)
        
        # 进程文本框
        self.process_text = scrolledtext.ScrolledText(process_frame, height=15, font=('Consolas', 9))
        self.process_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 控制按钮区域
        button_frame = ttk.Frame(right_panel)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(button_frame, text="🔄 刷新", command=self.force_refresh).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="⏸️ 暂停", command=self.toggle_monitoring).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="📋 复制", command=self.copy_process_info).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="🔔 测试告警", command=self.test_alarm).pack(side=tk.LEFT, padx=2)
        
        # Ollama统计信息
        self.ollama_stats_frame = ttk.LabelFrame(right_panel, text="Ollama进程统计")
        self.ollama_stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.ollama_count_label = ttk.Label(self.ollama_stats_frame, text="Ollama进程: 0")
        self.ollama_count_label.pack(pady=2)
        
        self.ollama_mem_label = ttk.Label(self.ollama_stats_frame, text="占用显存: 0 MB")
        self.ollama_mem_label.pack(pady=2)

    def create_chart_tab(self):
        """创建图表标签页"""
        self.chart_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.chart_tab, text="历史图表")
        
        # 图表控制面板
        control_frame = ttk.Frame(self.chart_tab)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(control_frame, text="图表设置:").pack(side=tk.LEFT, padx=5)
        
        self.chart_gpu_var = tk.StringVar(value="0")
        self.chart_gpu_menu = ttk.Combobox(control_frame, textvariable=self.chart_gpu_var, 
                                          state="readonly", width=10)
        self.chart_gpu_menu.pack(side=tk.LEFT, padx=5)
        
        self.chart_metric_var = tk.StringVar(value="gpu_util")
        metrics = [("GPU利用率", "gpu_util"), ("显存使用率", "mem_util"), 
                  ("已用显存", "memory_used"), ("温度", "temperature")]
        self.chart_metric_menu = ttk.Combobox(control_frame, textvariable=self.chart_metric_var,
                                             values=[m[1] for m in metrics], state="readonly", width=15)
        self.chart_metric_menu.pack(side=tk.LEFT, padx=5)
        
        self.chart_time_var = tk.StringVar(value="60")
        times = [("最近1分钟", "60"), ("最近5分钟", "300"), ("最近15分钟", "900"), ("最近1小时", "3600")]
        self.chart_time_menu = ttk.Combobox(control_frame, textvariable=self.chart_time_var,
                                           values=[t[1] for t in times], state="readonly", width=15)
        self.chart_time_menu.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(control_frame, text="更新图表", command=self.update_chart).pack(side=tk.LEFT, padx=5)
        
        # 图表显示区域
        chart_display_frame = ttk.Frame(self.chart_tab)
        chart_display_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 创建matplotlib图表
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("时间")
        self.ax.set_ylabel("数值")
        self.ax.grid(True, alpha=0.3)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_display_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 初始图表
        self.ax.plot([], [], label="GPU利用率", linewidth=2)
        self.ax.legend()
        self.fig.tight_layout()

    def create_settings_tab(self):
        """创建设置标签页"""
        self.settings_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text="设置")
        
        # 告警设置
        alarm_frame = ttk.LabelFrame(self.settings_tab, text="告警设置")
        alarm_frame.pack(fill=tk.X, padx=10, pady=5)
        
        settings_grid = ttk.Frame(alarm_frame)
        settings_grid.pack(padx=10, pady=10)
        
        # 温度告警
        ttk.Label(settings_grid, text="温度告警阈值 (°C):").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.temp_alarm_var = tk.StringVar(value=str(self.alarms["temperature"]))
        ttk.Entry(settings_grid, textvariable=self.temp_alarm_var, width=10).grid(row=0, column=1, pady=5)
        
        # GPU利用率告警
        ttk.Label(settings_grid, text="GPU利用率告警阈值 (%):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.gpu_util_alarm_var = tk.StringVar(value=str(self.alarms["gpu_util"]))
        ttk.Entry(settings_grid, textvariable=self.gpu_util_alarm_var, width=10).grid(row=1, column=1, pady=5)
        
        # 显存使用率告警
        ttk.Label(settings_grid, text="显存使用率告警阈值 (%):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.mem_util_alarm_var = tk.StringVar(value=str(self.alarms["mem_util"]))
        ttk.Entry(settings_grid, textvariable=self.mem_util_alarm_var, width=10).grid(row=2, column=1, pady=5)
        
        # 已用显存告警
        ttk.Label(settings_grid, text="已用显存告警阈值 (MB):").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.mem_used_alarm_var = tk.StringVar(value=str(self.alarms["memory_used"]))
        ttk.Entry(settings_grid, textvariable=self.mem_used_alarm_var, width=10).grid(row=3, column=1, pady=5)
        
        # Ollama设置
        ollama_frame = ttk.LabelFrame(self.settings_tab, text="Ollama设置")
        ollama_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(ollama_frame, text="Ollama进程关键词 (用逗号分隔):").pack(anchor=tk.W, padx=10, pady=5)
        self.ollama_keywords_var = tk.StringVar(value=", ".join(self.ollama_keywords))
        ttk.Entry(ollama_frame, textvariable=self.ollama_keywords_var, width=50).pack(padx=10, pady=5, fill=tk.X)
        
        # 刷新间隔设置
        refresh_frame = ttk.LabelFrame(self.settings_tab, text="监控设置")
        refresh_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(refresh_frame, text="刷新间隔 (毫秒):").pack(anchor=tk.W, padx=10, pady=5)
        self.refresh_interval_var = tk.StringVar(value=str(self.refresh_interval))
        ttk.Entry(refresh_frame, textvariable=self.refresh_interval_var, width=10).pack(padx=10, pady=5, anchor=tk.W)
        
        # 保存按钮
        button_frame = ttk.Frame(self.settings_tab)
        button_frame.pack(fill=tk.X, padx=10, pady=20)
        
        ttk.Button(button_frame, text="💾 保存设置", command=self.save_settings).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="🔄 恢复默认", command=self.reset_settings).pack(side=tk.LEFT, padx=5)

    def parse_nvidia_smi(self):
        """解析nvidia-smi输出，支持多GPU"""
        try:
            # 获取GPU数量和信息
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=count,name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',
                errors='ignore',
                timeout=5
            )
            
            if result.returncode != 0:
                return None, None, "nvidia-smi命令执行失败"
            
            gpu_count = 0
            gpu_info = {}
            
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                parts = line.split(', ')
                if len(parts) >= 4:
                    gpu_info[i] = {
                        'index': i,
                        'name': parts[1],
                        'memory_total': int(parts[2]),
                        'driver': parts[3]
                    }
                    gpu_count += 1
            
            if gpu_count == 0:
                return None, None, "未检测到NVIDIA GPU"
            
            # 获取详细GPU状态
            detail_result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,power.limit', '--format=csv,noheader,nounits'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',
                errors='ignore',
                timeout=5
            )
            
            detail_lines = detail_result.stdout.strip().split('\n')
            for line in detail_lines:
                parts = line.split(', ')
                if len(parts) >= 7:
                    gpu_idx = int(parts[0])
                    if gpu_idx in gpu_info:
                        gpu_info[gpu_idx].update({
                            'gpu_util': int(parts[1]),
                            'mem_util': int(parts[2]),
                            'memory_used': int(parts[3]),
                            'temperature': int(parts[4]),
                            'power_draw': float(parts[5]) if parts[5] != 'N/A' else 0,
                            'power_limit': float(parts[6]) if parts[6] != 'N/A' else 0
                        })
            
            # 获取进程信息
            process_result = subprocess.run(
                ['nvidia-smi', 'pmon', '-c', '1', '-s', 'm'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',
                errors='ignore',
                timeout=5
            )
            
            process_info = []
            if process_result.returncode == 0:
                lines = process_result.stdout.strip().split('\n')
                for line in lines[2:]:  # 跳过前两行标题
                    if line.strip() and not line.startswith('#'):
                        parts = line.split()
                        if len(parts) >= 6:
                            gpu_idx = int(parts[0]) if parts[0].isdigit() else 0
                            pid = parts[1]
                            process_name = ' '.join(parts[5:]) if len(parts) > 5 else parts[5]
                            
                            # 检查是否是Ollama相关进程
                            is_ollama = any(keyword.lower() in process_name.lower() 
                                          for keyword in self.ollama_keywords)
                            
                            process_info.append({
                                'gpu_idx': gpu_idx,
                                'pid': pid,
                                'type': parts[2],
                                'sm': parts[3],
                                'mem': int(parts[4]) if parts[4].isdigit() else 0,
                                'name': process_name,
                                'is_ollama': is_ollama
                            })
            
            return gpu_info, process_info, None
            
        except subprocess.TimeoutExpired:
            return None, None, "命令执行超时"
        except FileNotFoundError:
            return None, None, "未找到nvidia-smi命令，请确保NVIDIA驱动已安装"
        except Exception as e:
            return None, None, f"错误: {str(e)}"

    def update_gui(self, gpu_info, process_info, error_msg):
        """更新GUI显示"""
        if error_msg:
            self.status_label.config(text=f"状态: 错误 - {error_msg}", foreground="red")
            return
        
        try:
            # 更新GPU显示
            self.active_gpus = list(gpu_info.keys())
            self.update_gpu_display(gpu_info)
            
            # 更新进程显示
            self.process_info_cache = process_info
            self.update_process_display()
            
            # 更新Ollama统计
            self.update_ollama_stats(process_info)
            
            # 检查告警
            self.check_alarms(gpu_info)
            
            # 更新状态栏
            self.status_label.config(text=f"状态: 监控中 ({len(gpu_info)}个GPU)", foreground="green")
            self.gpu_count_label.config(text=f"GPU数量: {len(gpu_info)}")
            
            # 存储历史数据
            self.store_history_data(gpu_info)
            
        except Exception as e:
            self.status_label.config(text=f"状态: 更新错误", foreground="orange")

    def update_gpu_display(self, gpu_info):
        """更新GPU显示面板"""
        # 清理旧的内容
        for widget in self.gpu_scroll_frame.winfo_children():
            widget.destroy()
        
        # 更新GPU选择菜单
        gpu_options = [f"GPU {i}: {gpu_info[i]['name']}" for i in self.active_gpus]
        self.chart_gpu_menu['values'] = gpu_options
        if not self.chart_gpu_var.get() and gpu_options:
            self.chart_gpu_var.set(gpu_options[0])
        
        # 为每个GPU创建显示框架
        for gpu_idx in self.active_gpus:
            gpu = gpu_info[gpu_idx]
            
            frame = ttk.LabelFrame(self.gpu_scroll_frame, text=f"GPU {gpu_idx}: {gpu['name']}")
            frame.pack(fill=tk.X, padx=5, pady=5, expand=True)
            
            # GPU信息表格
            info_frame = ttk.Frame(frame)
            info_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # 创建指标显示
            metrics = [
                ("GPU利用率", f"{gpu['gpu_util']}%", gpu['gpu_util'], 100),
                ("显存使用率", f"{gpu['mem_util']}%", gpu['mem_util'], 100),
                ("显存使用", f"{gpu['memory_used']}/{gpu['memory_total']} MB", 
                 gpu['memory_used'], gpu['memory_total']),
                ("温度", f"{gpu['temperature']}°C", gpu['temperature'], 100),
                ("功耗", f"{gpu['power_draw']:.1f}/{gpu['power_limit']:.1f} W", 
                 gpu['power_draw'], gpu['power_limit'])
            ]
            
            for i, (label, text, value, max_val) in enumerate(metrics):
                row_frame = ttk.Frame(info_frame)
                row_frame.grid(row=i//2, column=i%2, sticky="ew", padx=5, pady=2)
                
                ttk.Label(row_frame, text=label, width=15, anchor="w").pack(side=tk.LEFT)
                
                # 进度条（适用于有最大值的指标）
                if max_val > 0 and label in ["GPU利用率", "显存使用率", "显存使用", "温度"]:
                    pb = ttk.Progressbar(row_frame, length=150, maximum=max_val)
                    pb['value'] = min(value, max_val)
                    
                    # 根据数值设置颜色
                    if label == "温度" and value > self.alarms["temperature"]:
                        pb.config(style="red.Horizontal.TProgressbar")
                    elif label == "GPU利用率" and value > self.alarms["gpu_util"]:
                        pb.config(style="red.Horizontal.TProgressbar")
                    elif label == "显存使用率" and value > self.alarms["mem_util"]:
                        pb.config(style="red.Horizontal.TProgressbar")
                    elif label == "显存使用" and value > self.alarms["memory_used"]:
                        pb.config(style="red.Horizontal.TProgressbar")
                    else:
                        pb.config(style="green.Horizontal.TProgressbar")
                    
                    pb.pack(side=tk.LEFT, padx=(10, 5))
                
                ttk.Label(row_frame, text=text, width=20).pack(side=tk.LEFT)
            
            self.gpu_frames.append(frame)

    def update_process_display(self):
        """更新进程显示"""
        if not hasattr(self, 'process_info_cache'):
            return
        
        self.process_text.delete(1.0, tk.END)
        
        # 过滤进程
        filter_type = self.process_filter.get()
        if filter_type == "ollama":
            filtered_processes = [p for p in self.process_info_cache if p['is_ollama']]
        else:
            filtered_processes = self.process_info_cache
        
        if not filtered_processes:
            self.process_text.insert(tk.END, "暂无进程信息\n")
            return
        
        # 添加表头
        header = f"{'GPU':<4} {'PID':<8} {'类型':<6} {'SM':<4} {'显存(MB)':<10} {'进程名'}\n"
        self.process_text.insert(tk.END, header)
        self.process_text.insert(tk.END, "-" * 80 + "\n")
        
        # 添加进程信息，高亮Ollama进程
        for proc in filtered_processes:
            line = f"{proc['gpu_idx']:<4} {proc['pid']:<8} {proc['type']:<6} {proc['sm']:<4} {proc['mem']:<10} {proc['name']}\n"
            
            # 高亮Ollama进程
            if proc['is_ollama']:
                self.process_text.insert(tk.END, line, 'ollama')
            else:
                self.process_text.insert(tk.END, line)
        
        # 配置标签样式
        self.process_text.tag_config('ollama', foreground='red', font=('Consolas', 9, 'bold'))

    def update_ollama_stats(self, process_info):
        """更新Ollama统计信息"""
        ollama_processes = [p for p in process_info if p['is_ollama']]
        total_mem = sum(p['mem'] for p in ollama_processes)
        
        self.ollama_count_label.config(text=f"Ollama进程: {len(ollama_processes)}")
        self.ollama_mem_label.config(text=f"占用显存: {total_mem} MB")

    def store_history_data(self, gpu_info):
        """存储历史数据用于图表"""
        current_time = time.time()
        
        for gpu_idx, gpu in gpu_info.items():
            if gpu_idx not in self.gpu_data_history:
                self.gpu_data_history[gpu_idx] = {
                    'timestamps': deque(maxlen=self.history_length),
                    'gpu_util': deque(maxlen=self.history_length),
                    'mem_util': deque(maxlen=self.history_length),
                    'memory_used': deque(maxlen=self.history_length),
                    'temperature': deque(maxlen=self.history_length)
                }
            
            history = self.gpu_data_history[gpu_idx]
            history['timestamps'].append(current_time)
            history['gpu_util'].append(gpu['gpu_util'])
            history['mem_util'].append(gpu['mem_util'])
            history['memory_used'].append(gpu['memory_used'])
            history['temperature'].append(gpu['temperature'])

    def update_chart(self):
        """更新历史图表"""
        try:
            # 获取选中的GPU和指标
            selected_gpu = self.chart_gpu_var.get()
            if not selected_gpu or not self.active_gpus:
                return
            
            gpu_idx = self.active_gpus[int(selected_gpu.split(":")[0].split()[1])]
            metric = self.chart_metric_var.get()
            time_range = int(self.chart_time_var.get())
            
            if gpu_idx not in self.gpu_data_history:
                return
            
            history = self.gpu_data_history[gpu_idx]
            if not history['timestamps']:
                return
            
            # 过滤指定时间范围内的数据
            current_time = time.time()
            start_time = current_time - time_range
            
            timestamps = np.array(history['timestamps'])
            values = np.array(history[metric])
            
            mask = timestamps >= start_time
            filtered_timestamps = timestamps[mask]
            filtered_values = values[mask]
            
            if len(filtered_timestamps) == 0:
                return
            
            # 转换为时间字符串
            time_labels = [datetime.fromtimestamp(ts).strftime('%H:%M:%S') 
                          for ts in filtered_timestamps]
            
            # 更新图表
            self.ax.clear()
            
            # 根据指标选择单位和颜色
            metric_names = {
                'gpu_util': ('GPU利用率 (%)', 'blue'),
                'mem_util': ('显存使用率 (%)', 'green'),
                'memory_used': ('已用显存 (MB)', 'purple'),
                'temperature': ('温度 (°C)', 'red')
            }
            
            label, color = metric_names.get(metric, ('指标', 'black'))
            
            self.ax.plot(time_labels, filtered_values, color=color, linewidth=2, label=label)
            self.ax.set_xlabel("时间")
            self.ax.set_ylabel(label)
            self.ax.set_title(f"GPU {gpu_idx} - {label} 历史趋势")
            self.ax.grid(True, alpha=0.3)
            self.ax.legend()
            
            # 旋转x轴标签
            plt.setp(self.ax.get_xticklabels(), rotation=45, ha='right')
            
            self.fig.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"更新图表错误: {e}")

    def check_alarms(self, gpu_info):
        """检查告警条件"""
        current_time = time.time()
        
        for gpu_idx, gpu in gpu_info.items():
            alarm_key = f"gpu_{gpu_idx}"
            
            # 检查各项指标
            alarms_triggered = []
            
            if gpu['temperature'] > self.alarms["temperature"]:
                alarms_triggered.append(f"温度过高: {gpu['temperature']}°C")
            
            if gpu['gpu_util'] > self.alarms["gpu_util"]:
                alarms_triggered.append(f"GPU利用率过高: {gpu['gpu_util']}%")
            
            if gpu['mem_util'] > self.alarms["mem_util"]:
                alarms_triggered.append(f"显存使用率过高: {gpu['mem_util']}%")
            
            if gpu['memory_used'] > self.alarms["memory_used"]:
                alarms_triggered.append(f"显存占用过高: {gpu['memory_used']}MB")
            
            # 触发告警
            if alarms_triggered and (alarm_key not in self.alarm_cooldown or 
                                     current_time - self.alarm_cooldown[alarm_key] > self.alarm_cooldown_time):
                message = f"GPU {gpu_idx} 告警:\n" + "\n".join(alarms_triggered)
                self.trigger_alarm(message, gpu_idx)
                self.alarm_cooldown[alarm_key] = current_time

    def trigger_alarm(self, message, gpu_idx):
        """触发告警"""
        # 显示GUI警告
        self.root.after(0, lambda: messagebox.showwarning(f"GPU {gpu_idx} 告警", message))
        
        # 发送系统通知
        if HAS_PLYER:
            try:
                notification.notify(
                    title=f"GPU {gpu_idx} 告警",
                    message=message[:256],  # 限制长度
                    timeout=10
                )
            except:
                pass
        
        # 在状态栏显示警告
        self.status_label.config(text=f"状态: 告警 - GPU {gpu_idx}", foreground="red")

    def test_alarm(self):
        """测试告警功能"""
        if HAS_PLYER:
            notification.notify(
                title="测试告警",
                message="GPU监控告警系统测试正常",
                timeout=5
            )
            messagebox.showinfo("测试", "告警测试已发送")
        else:
            messagebox.showwarning("测试", "plyer库未安装，无法发送系统通知")

    def save_settings(self):
        """保存设置"""
        try:
            # 更新告警设置
            self.alarms = {
                "temperature": int(self.temp_alarm_var.get()),
                "gpu_util": int(self.gpu_util_alarm_var.get()),
                "mem_util": int(self.mem_util_alarm_var.get()),
                "memory_used": int(self.mem_used_alarm_var.get())
            }
            
            # 更新Ollama关键词
            keywords = [k.strip() for k in self.ollama_keywords_var.get().split(',')]
            self.ollama_keywords = keywords if keywords else ["ollama"]
            
            # 更新刷新间隔
            self.refresh_interval = int(self.refresh_interval_var.get())
            
            # 保存到配置
            self.config.update({
                "alarms": self.alarms,
                "ollama_keywords": self.ollama_keywords,
                "refresh_interval": self.refresh_interval
            })
            
            self.save_config()
            
            messagebox.showinfo("设置", "设置已保存")
            
        except ValueError as e:
            messagebox.showerror("错误", f"设置值无效: {e}")

    def reset_settings(self):
        """恢复默认设置"""
        default_config = {
            "alarms": {
                "temperature": 80,
                "gpu_util": 95,
                "mem_util": 95,
                "memory_used": 14000
            },
            "ollama_keywords": ["ollama", "llama", "qwen", "deepseek"],
            "refresh_interval": 2000
        }
        
        self.temp_alarm_var.set(str(default_config["alarms"]["temperature"]))
        self.gpu_util_alarm_var.set(str(default_config["alarms"]["gpu_util"]))
        self.mem_util_alarm_var.set(str(default_config["alarms"]["mem_util"]))
        self.mem_used_alarm_var.set(str(default_config["alarms"]["memory_used"]))
        self.ollama_keywords_var.set(", ".join(default_config["ollama_keywords"]))
        self.refresh_interval_var.set(str(default_config["refresh_interval"]))
        
        messagebox.showinfo("设置", "已恢复默认设置")

    def monitoring_loop(self):
        """监控循环"""
        while True:
            if self.is_monitoring:
                gpu_info, process_info, error = self.parse_nvidia_smi()
                if gpu_info or error:
                    self.root.after(0, self.update_gui, gpu_info, process_info, error)
            
            time.sleep(self.refresh_interval / 1000)

    def force_refresh(self):
        """手动刷新"""
        gpu_info, process_info, error = self.parse_nvidia_smi()
        self.update_gui(gpu_info, process_info, error)

    def toggle_monitoring(self):
        """切换监控状态"""
        self.is_monitoring = not self.is_monitoring
        if self.is_monitoring:
            self.status_label.config(text="状态: 监控中", foreground="green")
        else:
            self.status_label.config(text="状态: 已暂停", foreground="gray")

    def copy_process_info(self):
        """复制进程信息"""
        try:
            process_text = self.process_text.get(1.0, tk.END).strip()
            if process_text:
                self.root.clipboard_clear()
                self.root.clipboard_append(process_text)
                self.status_label.config(text="状态: 进程信息已复制", foreground="blue")
                self.root.after(2000, lambda: self.status_label.config(
                    text="状态: 监控中" if self.is_monitoring else "状态: 已暂停", 
                    foreground="green" if self.is_monitoring else "gray"))
        except:
            pass

    def update_time(self):
        """更新状态栏时间"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.time_label.config(text=current_time)
        self.root.after(1000, self.update_time)

    def on_closing(self):
        """关闭窗口时的处理"""
        self.is_monitoring = False
        time.sleep(0.5)  # 等待监控线程结束
        self.root.destroy()

def main():
    """主函数"""
    root = tk.Tk()
    
    # 设置样式
    style = ttk.Style()
    style.theme_use('clam')
    
    # 自定义进度条样式
    style.configure('green.Horizontal.TProgressbar', background='#2ecc71')
    style.configure('red.Horizontal.TProgressbar', background='#e74c3c')
    style.configure('orange.Horizontal.TProgressbar', background='#f39c12')
    style.configure('blue.Horizontal.TProgressbar', background='#3498db')
    
    # 创建应用
    app = EnhancedGPUMonitor(root)
    
    # 运行主循环
    root.mainloop()

if __name__ == "__main__":
    # 检查依赖
    try:
        import matplotlib
        print("Matplotlib版本:", matplotlib.__version__)
    except ImportError:
        print("错误: 需要安装matplotlib库")
        print("请运行: pip install matplotlib")
        exit(1)
    
    if not HAS_PLYER:
        print("警告: plyer库未安装，系统通知功能将不可用")
        print("如需使用通知功能，请运行: pip install plyer")
    
    main()