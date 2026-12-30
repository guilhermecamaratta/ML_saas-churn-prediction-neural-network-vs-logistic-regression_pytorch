"""Sample the GPU driver while preserving its clock and power settings."""

import csv
import subprocess
import threading


class GPUMonitor:
    def __init__(self, path, model_name="", enabled=True):
        self.path = path
        self.model_name = model_name
        # Skip sampling when the work runs on the CPU, so idle GPU readings stay out of the report.
        self.enabled = enabled
        self.stop = threading.Event()
        self.error = None
        self.rows = []

    def __enter__(self):
        self.thread = threading.Thread(target=self._collect, daemon=True)
        self.thread.start()
        return self

    def _collect(self):
        fields = "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw"
        while self.enabled and not self.stop.is_set():
            try:
                process = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "--id=0"],
                    capture_output=True, text=True, timeout=8,
                    # Hide the console window on Windows. Other systems lack this flag.
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if process.returncode != 0:
                    self.error = process.stderr.strip()
                    break
                self.rows.append(next(csv.reader([process.stdout.strip()])))
            except (OSError, subprocess.TimeoutExpired) as error:
                self.error = str(error)
                break
            self.stop.wait(1)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=10)
        with self.path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp", "gpu_utilization_pct", "memory_mib", "temperature_c", "power_w", "model"])
            writer.writerows([*row, self.model_name] for row in self.rows)

    def summary(self):
        utilizations = []
        temperatures = []
        for row in self.rows:
            try:
                utilizations.append(float(row[1]))
                temperatures.append(float(row[3]))
            except ValueError:
                pass
        return {"samples": len(self.rows), "monitoring_error": self.error,
                "peak_utilization_pct": max(utilizations, default=None),
                "mean_utilization_pct": sum(utilizations) / len(utilizations) if utilizations else None,
                "max_temperature_c": max(temperatures, default=None)}
