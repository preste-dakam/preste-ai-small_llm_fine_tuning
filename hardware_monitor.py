import threading
import time
import json

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
except ImportError:
    pynvml = None

class HardwareMonitor:
    """
    Continuously monitors CPU, System RAM, and Multi-GPU (VRAM & Compute) 
    utilization in a background thread.
    """
    def __init__(self, interval=0.5):
        global pynvml # ⬅️ ADD THIS LINE to fix the scope issue
        
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = None
        self.num_gpus = 0
        
        if pynvml:
            try:
                pynvml.nvmlInit()
                self.num_gpus = pynvml.nvmlDeviceGetCount()
            except pynvml.NVMLError as e:
                print(f"⚠️ NVML Initialization failed: {e}")
                pynvml = None # Fallback if run on CPU-only node

    def _monitor(self):
        # Prime the psutil cpu_percent measurement
        if psutil:
            psutil.cpu_percent(None)

        while not self.stop_event.is_set():
            sample = {"time": time.time()}
            
            if psutil:
                sample["cpu_percent"] = psutil.cpu_percent(None)
                sample["ram_percent"] = psutil.virtual_memory().percent
            
            if pynvml:
                gpu_stats = []
                for i in range(self.num_gpus):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_stats.append({
                        "gpu_id": i,
                        "util_percent": util.gpu,
                        "mem_used_gb": mem.used / (1024**3),
                        "mem_total_gb": mem.total / (1024**3)
                    })
                sample["gpus"] = gpu_stats
            
            self.samples.append(sample)
            time.sleep(self.interval)

    def start(self):
        """Starts the background monitoring thread."""
        self.samples = []
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        """Stops the monitoring thread and compiles the averages."""
        self.stop_event.set()
        if self.thread:
            self.thread.join()
            
    def get_summary(self):
        """Calculates averages and maximums from the collected samples."""
        if not self.samples:
            return {"error": "No samples collected"}

        n = len(self.samples)
        
        summary = {
            "duration_seconds": round(self.samples[-1]["time"] - self.samples[0]["time"], 2),
            "samples_collected": n,
        }

        # System Compute Metrics
        if "cpu_percent" in self.samples[0]:
            cpu_vals = [s["cpu_percent"] for s in self.samples]
            ram_vals = [s["ram_percent"] for s in self.samples]
            summary["system"] = {
                "cpu_avg_percent": round(sum(cpu_vals) / n, 2),
                "cpu_max_percent": round(max(cpu_vals), 2),
                "ram_avg_percent": round(sum(ram_vals) / n, 2),
            }

        # GPU Compute Metrics
        if "gpus" in self.samples[0]:
            summary["gpus"] = {}
            for i in range(self.num_gpus):
                util_vals = [s["gpus"][i]["util_percent"] for s in self.samples]
                vram_vals = [s["gpus"][i]["mem_used_gb"] for s in self.samples]
                
                summary["gpus"][f"gpu_{i}"] = {
                    "compute_avg_percent": round(sum(util_vals) / n, 2),
                    "compute_max_percent": max(util_vals),
                    "vram_used_avg_gb": round(sum(vram_vals) / n, 2),
                    "vram_used_max_gb": round(max(vram_vals), 2),
                    "vram_total_gb": round(self.samples[0]["gpus"][i]["mem_total_gb"], 2)
                }
                
        return summary