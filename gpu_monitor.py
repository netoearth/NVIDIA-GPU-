import tkinter as tk
from tkinter import ttk, scrolledtext
import subprocess
import threading
import re
import time

class GPUMonitorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("NVIDIA GPU 监控器 (类似任务管理器)")
        self.root.geometry("850x550")
        
        # 设置定期刷新时间（毫秒）
        self.refresh_interval = 2000
        
        # 创建GUI布局
        self.setup_ui()
        
        # 启动监控线程
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self.monitoring_loop, daemon=True)
        self.monitor_thread.start()

    def setup_ui(self):
        """创建和布局所有GUI组件"""
        # 顶部标题和状态栏
        title_frame = tk.Frame(self.root)
        title_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(title_frame, text="🎮 NVIDIA GPU 状态监控", font=('Arial', 14, 'bold')).pack(side=tk.LEFT)
        self.status_label = tk.Label(title_frame, text="状态: 正在监控...", fg="green")
        self.status_label.pack(side=tk.RIGHT)
        
        # 关键指标框架 - 使用网格布局
        metrics_frame = tk.LabelFrame(self.root, text="关键指标", padx=10, pady=10)
        metrics_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 创建指标标签和进度条
        self.metric_widgets = {}
        metrics = [
            ("gpu_util", "GPU 利用率 (%)", 0, 100),
            ("mem_util", "显存使用率 (%)", 0, 100),
            ("memory_used", "已用显存 (MB)", 0, 16384),  # RTX 5060 Ti 16GB = 16384 MB
            ("temperature", "GPU 温度 (°C)", 0, 100)
        ]
        
        for i, (key, label, min_val, max_val) in enumerate(metrics):
            row_frame = tk.Frame(metrics_frame)
            row_frame.grid(row=i, column=0, sticky="ew", pady=5)
            
            tk.Label(row_frame, text=label, width=20, anchor="w").pack(side=tk.LEFT)
            
            # 进度条
            pb = ttk.Progressbar(row_frame, length=300, mode='determinate', maximum=max_val)
            pb.pack(side=tk.LEFT, padx=(10,5))
            
            # 数值标签
            val_label = tk.Label(row_frame, text="0", width=10, font=('Arial', 10))
            val_label.pack(side=tk.LEFT)
            
            self.metric_widgets[key] = {'pb': pb, 'label': val_label, 'max': max_val}
        
        # 进程信息区域
        process_frame = tk.LabelFrame(self.root, text="GPU 进程信息", padx=10, pady=10)
        process_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 带滚动条的文本框
        self.process_text = scrolledtext.ScrolledText(process_frame, height=10, font=('Consolas', 9))
        self.process_text.pack(fill=tk.BOTH, expand=True)
        
        # 控制按钮区域
        button_frame = tk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Button(button_frame, text="🔄 手动刷新", command=self.force_refresh).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="⏸️ 暂停", command=self.toggle_monitoring).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="📋 复制进程信息", command=self.copy_process_info).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="❌ 退出", command=self.root.quit, bg="#ff6b6b").pack(side=tk.RIGHT, padx=5)
        
        # 底部信息栏
        self.info_label = tk.Label(self.root, text="", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.info_label.pack(fill=tk.X, side=tk.BOTTOM)

    def parse_nvidia_smi(self):
        """执行nvidia-smi命令并解析输出（已修复编码问题）"""
        try:
            # 执行命令，捕获标准输出 - 已修复编码问题
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,name', '--format=csv,noheader,nounits'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',  # 明确指定编码
                errors='ignore',   # 忽略无法解码的字符
                timeout=5
            )
            
            # 获取进程信息
            process_result = subprocess.run(
                ['nvidia-smi', 'pmon', '-c', '1'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding='utf-8',  # 同样指定编码
                errors='ignore',
                timeout=5
            )
            
            return result.stdout.strip(), process_result.stdout.strip(), None
            
        except subprocess.TimeoutExpired:
            return None, None, "命令执行超时"
        except FileNotFoundError:
            return None, None, "未找到nvidia-smi命令，请确保NVIDIA驱动已安装"
        except Exception as e:
            return None, None, f"错误: {str(e)}"

    def update_gui(self, gpu_data, process_data, error_msg):
        """更新GUI显示"""
        if error_msg:
            self.status_label.config(text=f"状态: 错误 - {error_msg}", fg="red")
            self.info_label.config(text="最后更新: 获取数据失败")
            return
            
        try:
            # 解析GPU数据 (格式: gpu_util, mem_util, mem_used, mem_total, temp, name)
            values = gpu_data.split(', ')
            if len(values) >= 6:
                gpu_util = int(values[0])
                mem_util = int(values[1])
                mem_used = int(values[2])
                mem_total = int(values[3])
                temp = int(values[4])
                gpu_name = values[5]
                
                # 计算显存使用率
                mem_percent = (mem_used / mem_total) * 100 if mem_total > 0 else 0
                
                # 更新进度条和标签
                self.update_metric('gpu_util', gpu_util)
                self.update_metric('mem_util', mem_percent)
                self.update_metric('memory_used', mem_used)
                self.update_metric('temperature', temp)
                
                # 更新进程信息
                self.process_text.delete(1.0, tk.END)
                if process_data:
                    # 美化进程信息显示
                    lines = process_data.strip().split('\n')
                    if len(lines) > 0:
                        header = lines[0] if len(lines) > 1 else "#  PID  Type    Sm   Mem   Command"
                        self.process_text.insert(tk.END, header + '\n')
                        self.process_text.insert(tk.END, '-' * 50 + '\n')
                        
                        for line in lines[1:]:
                            if line.strip() and not line.startswith('#'):
                                self.process_text.insert(tk.END, line + '\n')
                
                # 更新状态栏
                self.status_label.config(text=f"状态: 监控中 - {gpu_name}", fg="green")
                self.info_label.config(text=f"最后更新: {time.strftime('%Y-%m-%d %H:%M:%S')} | 总显存: {mem_total} MB")
                
        except Exception as e:
            self.status_label.config(text=f"状态: 数据解析错误", fg="orange")
            self.info_label.config(text=f"错误: {str(e)}")

    def update_metric(self, key, value):
        """更新单个指标显示"""
        if key in self.metric_widgets:
            widget = self.metric_widgets[key]
            max_val = widget['max']
            
            # 更新进度条
            display_value = min(value, max_val)
            widget['pb']['value'] = display_value
            
            # 根据数值设置颜色
            if key == 'temperature':
                if value > 80:
                    widget['pb']['style'] = 'red.Horizontal.TProgressbar'
                elif value > 70:
                    widget['pb']['style'] = 'orange.Horizontal.TProgressbar'
                else:
                    widget['pb']['style'] = 'green.Horizontal.TProgressbar'
            elif key in ['gpu_util', 'mem_util']:
                if value > 90:
                    widget['pb']['style'] = 'red.Horizontal.TProgressbar'
                elif value > 70:
                    widget['pb']['style'] = 'orange.Horizontal.TProgressbar'
                else:
                    widget['pb']['style'] = 'blue.Horizontal.TProgressbar'
            
            # 更新数值标签
            unit = '%' if 'util' in key else ' MB' if 'memory' in key else '°C'
            widget['label'].config(text=f"{value:.1f}{unit}")

    def monitoring_loop(self):
        """监控循环，在独立线程中运行"""
        while self.is_monitoring:
            gpu_data, process_data, error = self.parse_nvidia_smi()
            
            # 在主线程中更新GUI
            self.root.after(0, self.update_gui, gpu_data, process_data, error)
            
            # 等待刷新间隔
            time.sleep(self.refresh_interval / 1000)

    def force_refresh(self):
        """手动刷新按钮回调"""
        gpu_data, process_data, error = self.parse_nvidia_smi()
        self.update_gui(gpu_data, process_data, error)

    def toggle_monitoring(self):
        """暂停/继续监控"""
        self.is_monitoring = not self.is_monitoring
        if self.is_monitoring:
            self.status_label.config(text="状态: 监控中", fg="green")
            # 重启监控线程
            self.monitor_thread = threading.Thread(target=self.monitoring_loop, daemon=True)
            self.monitor_thread.start()
        else:
            self.status_label.config(text="状态: 已暂停", fg="gray")

    def copy_process_info(self):
        """复制进程信息到剪贴板"""
        try:
            process_text = self.process_text.get(1.0, tk.END).strip()
            if process_text:
                self.root.clipboard_clear()
                self.root.clipboard_append(process_text)
                self.status_label.config(text="状态: 进程信息已复制到剪贴板", fg="blue")
                self.root.after(2000, lambda: self.status_label.config(text="状态: 监控中", fg="green"))
        except:
            pass

def main():
    root = tk.Tk()
    
    # 设置进度条样式
    style = ttk.Style()
    style.theme_use('clam')
    
    style.configure('blue.Horizontal.TProgressbar', background='#3498db')
    style.configure('green.Horizontal.TProgressbar', background='#2ecc71')
    style.configure('orange.Horizontal.TProgressbar', background='#f39c12')
    style.configure('red.Horizontal.TProgressbar', background='#e74c3c')
    
    app = GPUMonitorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()