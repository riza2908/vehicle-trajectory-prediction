import os
import sys
import csv
import traci

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    raise EnvironmentError("Please set SUMO_HOME")

os.makedirs("data", exist_ok=True)

sumo_config = "nguyen.sumocfg"
output_file = "data/trajectory.csv"
max_steps = 3600  # 1 hour simulation

traci.start(["sumo", "-c", sumo_config])

with open(output_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    
    # header
    writer.writerow(["time", "vehicle_id", "x", "y", "speed"])
    
    for step in range(max_steps):
        traci.simulationStep()
        vehicle_ids = traci.vehicle.getIDList()
        for vid in vehicle_ids:
            x, y = traci.vehicle.getPosition(vid)
            speed = traci.vehicle.getSpeed(vid)
            writer.writerow([step, vid, x, y, speed])

traci.close()