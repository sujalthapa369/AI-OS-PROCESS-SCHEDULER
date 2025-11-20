import copy

def simulate_fcfs(processes):
    """
    First-Come, First-Served (FCFS) Scheduling.
    processes: list of dicts {'id', 'arrival_time', 'burst_time', 'priority'}
    Returns: schedule list [{'id', 'start', 'finish'}]
    """
    # Sort by arrival time
    procs = sorted(processes, key=lambda x: x['arrival_time'])
    schedule = []
    current_time = 0
    
    for p in procs:
        if current_time < p['arrival_time']:
            current_time = p['arrival_time']
        
        start = current_time
        finish = start + p['burst_time']
        schedule.append({
            'id': p.get('id', 'P?'),
            'start': start,
            'finish': finish,
            'algorithm': 'FCFS'
        })
        current_time = finish
        
    return schedule

def simulate_sjf(processes):
    """
    Shortest Job First (SJF) - Non-preemptive.
    """
    # Sort by arrival time initially
    procs = sorted(processes, key=lambda x: x['arrival_time'])
    schedule = []
    current_time = 0
    completed = []
    
    while len(completed) < len(procs):
        # Find available processes
        available = [p for p in procs if p not in completed and p['arrival_time'] <= current_time]
        
        if not available:
            # Jump to next arrival
            remaining = [p for p in procs if p not in completed]
            if remaining:
                next_arrival = min(remaining, key=lambda x: x['arrival_time'])['arrival_time']
                current_time = next_arrival
                continue
            else:
                break
        
        # Select process with shortest burst time
        shortest = min(available, key=lambda x: x['burst_time'])
        
        start = current_time
        finish = start + shortest['burst_time']
        schedule.append({
            'id': shortest.get('id', 'P?'),
            'start': start,
            'finish': finish,
            'algorithm': 'SJF'
        })
        current_time = finish
        completed.append(shortest)
        
    return schedule

def simulate_priority(processes):
    """
    Priority Scheduling - Non-preemptive (Lower number = Higher priority).
    """
    procs = sorted(processes, key=lambda x: x['arrival_time'])
    schedule = []
    current_time = 0
    completed = []
    
    while len(completed) < len(procs):
        available = [p for p in procs if p not in completed and p['arrival_time'] <= current_time]
        
        if not available:
            remaining = [p for p in procs if p not in completed]
            if remaining:
                next_arrival = min(remaining, key=lambda x: x['arrival_time'])['arrival_time']
                current_time = next_arrival
                continue
            else:
                break
        
        # Select process with highest priority (lowest number)
        highest_priority = min(available, key=lambda x: x['priority'])
        
        start = current_time
        finish = start + highest_priority['burst_time']
        schedule.append({
            'id': highest_priority.get('id', 'P?'),
            'start': start,
            'finish': finish,
            'algorithm': 'Priority'
        })
        current_time = finish
        completed.append(highest_priority)
        
    return schedule

def simulate_rr(processes, quantum=2):
    """
    Round Robin (RR) Scheduling.
    """
    procs = sorted(processes, key=lambda x: x['arrival_time'])
    # Create a queue and track remaining burst time
    queue = []
    remaining_burst = {p['id']: p['burst_time'] for p in procs}
    schedule = []
    current_time = 0
    
    # Add initial processes to queue
    # We need to keep track of which processes have "arrived"
    arrived_indices = set()
    
    # Helper to add newly arrived processes
    def add_arrived_processes(time):
        for i, p in enumerate(procs):
            if i not in arrived_indices and p['arrival_time'] <= time:
                queue.append(p)
                arrived_indices.add(i)
    
    # Initial check
    if procs:
        current_time = procs[0]['arrival_time']
        add_arrived_processes(current_time)
        
    while queue or len(arrived_indices) < len(procs):
        if not queue:
            # Jump to next arrival
            remaining = [p for i, p in enumerate(procs) if i not in arrived_indices]
            if remaining:
                next_arrival = min(remaining, key=lambda x: x['arrival_time'])['arrival_time']
                current_time = next_arrival
                add_arrived_processes(current_time)
            else:
                break
                
        current_proc = queue.pop(0)
        pid = current_proc['id']
        
        burst = min(remaining_burst[pid], quantum)
        start = current_time
        finish = start + burst
        
        schedule.append({
            'id': pid,
            'start': start,
            'finish': finish,
            'algorithm': 'RR'
        })
        
        remaining_burst[pid] -= burst
        current_time = finish
        
        # Check for new arrivals before re-queueing current process
        add_arrived_processes(current_time)
        
        if remaining_burst[pid] > 0:
            queue.append(current_proc)
            
    return schedule

def generate_gantt_data(schedule):
    """
    Converts schedule to a format suitable for Plotly Gantt charts.
    """
    df_data = []
    for item in schedule:
        df_data.append({
            'Task': item['id'],
            'Start': item['start'],
            'Finish': item['finish'],
            'Resource': item['algorithm']
        })
    return df_data
