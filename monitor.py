"""Read-only process telemetry and persistent host resource history."""
import sqlite3
from threading import Lock
from time import monotonic

import pandas as pd
import psutil

from core import FEATURES

CLASS_NAMES = {
    "browser": ("chrome", "firefox", "msedge", "opera", "brave"),
    "database": ("postgres", "mysql", "mongod", "redis", "sqlservr"),
    "build compiler": ("gcc", "clang", "javac", "msbuild", "ninja", "cl.exe"),
    "web server": ("nginx", "apache", "httpd", "w3wp"),
    "batch analytics": ("python", "java", "spark", "rscript"),
}

PROCESS_COLUMNS = ["pid", "name", "process_class", *FEATURES]
HOST_COLUMNS = ["timestamp", "cpu", "ram", "threads", "disk_read", "disk_write",
                "process_count", "alerts", "readable_io"]


def guess_class(name):
    name = name.lower()
    return next((group for group, words in CLASS_NAMES.items()
                 if any(word in name for word in words)), "idle service")


def throughput(current, previous, interval):
    if current is None or previous is None or interval <= 0:
        return None
    change = current - previous
    return change / interval / 1_000_000 if change >= 0 else None


class Monitor:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(exist_ok=True)
        self.lock = Lock()
        self.previous = {}
        self.last_sample = None
        self.host_previous = None
        self.rows = pd.DataFrame(columns=PROCESS_COLUMNS)
        self.host = None
        with sqlite3.connect(self.path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS snapshots (
                    timestamp TEXT PRIMARY KEY, cpu REAL, ram REAL, threads INTEGER,
                    disk_read REAL, disk_write REAL, process_count INTEGER,
                    alerts INTEGER, readable_io INTEGER
                )
            """)

    def collect(self, bundle):
        with self.lock:
            now = monotonic()
            if self.last_sample is not None and now - self.last_sample < 1:
                return self.rows, self.host
            rows, current = [], {}
            for pid in psutil.pids():
                try:
                    process = psutil.Process(pid)
                    with process.oneshot():
                        name = process.name()
                        identity = (process.pid, process.create_time())
                        cpu = process.cpu_times()
                        cpu_total = cpu.user + cpu.system
                        ram, threads = process.memory_percent(), process.num_threads()
                        try:
                            io = process.io_counters()
                        except (psutil.Error, NotImplementedError, AttributeError, OSError):
                            io = None
                except (psutil.Error, OSError):
                    continue
                measured = monotonic()
                current[identity] = (measured, cpu_total, io)
                previous = self.previous.get(identity)
                utilization = read = write = None
                if previous is not None:
                    stamp, previous_cpu, previous_io = previous
                    interval = measured - stamp
                    utilization = max(0, cpu_total - previous_cpu) / interval * 100
                    if io is not None and previous_io is not None:
                        read = throughput(io.read_bytes, previous_io.read_bytes, interval)
                        write = throughput(io.write_bytes, previous_io.write_bytes, interval)
                rows.append((process.pid, name, guess_class(name), utilization, ram, threads, read, write))

            times = psutil.cpu_times()
            idle = times.idle + getattr(times, "iowait", 0)
            total = sum(times) - getattr(times, "guest", 0) - getattr(times, "guest_nice", 0)
            disk = psutil.disk_io_counters()
            host_cpu = host_read = host_write = None
            if self.host_previous is not None:
                previous_total, previous_idle, previous_disk = self.host_previous
                elapsed = now - self.last_sample
                if total > previous_total:
                    host_cpu = min(100, max(0, 100 * (1 - (idle - previous_idle) / (total - previous_total))))
                if disk is not None and previous_disk is not None:
                    host_read = throughput(disk.read_bytes, previous_disk.read_bytes, elapsed)
                    host_write = throughput(disk.write_bytes, previous_disk.write_bytes, elapsed)
            self.host_previous = total, idle, disk
            self.last_sample, self.previous = now, current
            self.rows = pd.DataFrame(rows, columns=PROCESS_COLUMNS)
            self.rows["anomaly_score"] = float("nan")
            self.rows["status"] = "Awaiting CPU sample"
            ready = self.rows.cpu.notna()
            if bundle is not None and ready.any():
                matrix = bundle["builder"].transform(self.rows.loc[ready], bundle["groups"])
                scores = bundle["model"].predict_proba(matrix)[:, 1]
                self.rows.loc[ready, "anomaly_score"] = scores
                self.rows.loc[ready, "status"] = [
                    "Alert" if score >= bundle["threshold"] else "Below threshold" for score in scores
                ]
            elif bundle is None:
                self.rows.loc[ready, "status"] = "Model unavailable"
            alerts = int(self.rows.status.eq("Alert").sum()) if bundle and ready.any() else None
            readable_io = int(self.rows.disk_read.notna().sum())
            self.host = dict(zip(HOST_COLUMNS, [
                pd.Timestamp.now(tz="UTC").isoformat(), host_cpu, psutil.virtual_memory().percent,
                int(self.rows.threads.sum()), host_read, host_write, len(self.rows), alerts, readable_io,
            ]))
            if host_cpu is not None:
                with sqlite3.connect(self.path) as connection:
                    connection.execute("INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                       tuple(self.host.values()))
            return self.rows, self.host

    def history(self, hours):
        cutoff = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)).isoformat()
        with sqlite3.connect(self.path) as connection:
            frame = pd.read_sql_query("SELECT * FROM snapshots WHERE timestamp >= ? ORDER BY timestamp",
                                      connection, params=(cutoff,))
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, format="ISO8601")
        return frame
