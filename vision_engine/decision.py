import time
import threading

class TrafficDecisionEngine:
    def __init__(self, publish_callback, green_duration=10, yellow_duration=2, starvation_threshold=60):
        self.publish_callback = publish_callback
        self.green_duration = green_duration
        self.yellow_duration = yellow_duration
        self.starvation_threshold = starvation_threshold
        
        self.active_lane = None
        self.last_switch_time = time.time()
        
        # Tracks how long each lane has been waiting (time since it was last green)
        self.wait_times = {1: time.time(), 2: time.time(), 3: time.time(), 4: time.time()}
        
        self.running = False
        self.decision_thread = None
        self.latest_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    def update_counts(self, counts):
        self.latest_counts = counts

    def _decision_loop(self):
        while self.running:
            counts = self.latest_counts
            
            current_time = time.time()
            time_since_switch = current_time - self.last_switch_time
            
            if self.active_lane is None or time_since_switch >= self.green_duration:
                # Check for starvation
                starved_lanes = [lane for lane, last_green in self.wait_times.items() 
                                 if lane != self.active_lane and (current_time - last_green) > self.starvation_threshold]
                
                if starved_lanes:
                    next_lane = max(starved_lanes, key=lambda l: current_time - self.wait_times[l])
                    print(f"Starvation trigger for lane {next_lane}")
                else:
                    # Pick the lane with the most cars, excluding the currently active one
                    other_lanes = {l: c for l, c in counts.items() if l != self.active_lane}
                    if not other_lanes:
                        next_lane = 1
                    else:
                        next_lane = max(other_lanes, key=other_lanes.get)
                        
                if next_lane != self.active_lane:
                    self.active_lane = next_lane
                    self.last_switch_time = time.time()
                    self.wait_times[next_lane] = time.time()
                    
                    print(f"Switching to Lane {self.active_lane}")
                    self.publish_callback(self.active_lane)
            
            time.sleep(1) # check once a second

    def start(self):
        self.running = True
        self.decision_thread = threading.Thread(target=self._decision_loop, daemon=True)
        self.decision_thread.start()

    def stop(self):
        self.running = False
        if self.decision_thread:
            self.decision_thread.join()
