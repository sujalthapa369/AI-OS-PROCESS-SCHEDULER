import psutil
import time
import random

def get_running_processes(limit=15):
    """
    Fetches running processes and formats them for the scheduler model.
    """
    processes = []
    for proc in psutil.process_iter(['pid', 'name', 'create_time', 'cpu_times', 'nice']):
        try:
            info = proc.info
            
            # Calculate arrival time (relative to now, normalized)
            # We'll use a small random offset to simulate recent arrival for visualization
            arrival_time = random.uniform(0, 5) 
            
            # Burst time: approximate using user + system time
            cpu_times = info['cpu_times']
            burst_time = (cpu_times.user + cpu_times.system) if cpu_times else random.uniform(1, 10)
            if burst_time == 0:
                burst_time = random.uniform(0.1, 2.0) # Avoid 0 burst time
                
            # Priority: Map nice value (-20 to 19) to 1-10 scale
            # Nice -20 (high priority) -> 1
            # Nice 19 (low priority) -> 10
            nice = info['nice'] or 0
            # Normalize -20..19 to 0..1
            norm_nice = (nice + 20) / 39
            priority = int(1 + norm_nice * 9)
            
            # IO Wait: Hard to get instantaneous per-process IO wait on all OSs without root/admin
            # We will simulate it based on process type or random for this demo
            io_wait_time = random.uniform(0, burst_time * 0.5)
            
            processes.append({
                'id': f"{info['name']} ({info['pid']})",
                'arrival_time': round(arrival_time, 2),
                'burst_time': round(burst_time, 2),
                'priority': priority,
                'io_wait_time': round(io_wait_time, 2)
            })
            
            if len(processes) >= limit:
                break
                
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
            
    return processes

if __name__ == "__main__":
    procs = get_running_processes()
    for p in procs:
        print(p)
