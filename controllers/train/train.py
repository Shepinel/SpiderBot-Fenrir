# train.py
from controller import Supervisor

# Constants
TIMESTEP = 32
RESET_INTERVAL = 1200.0  # seconds

# Supervisor setup
supervisor = Supervisor()
start_time = supervisor.getTime()
save_emitter = supervisor.getDevice("save_signal_emitter")
save_emitter.setChannel(1)

print("[TRAIN] Supervisor started.")

# Main loop
while supervisor.step(TIMESTEP) != -1:
    current_time = supervisor.getTime()
    elapsed = current_time - start_time

    if int(current_time) % 5 == 0:
        print(f"[TRAIN] Elapsed Time: {elapsed:.2f}s")

    if elapsed >= RESET_INTERVAL:
        print("[TRAIN] Sending save signal...")
        save_emitter.send(b"SAVE")
        supervisor.step(2 * TIMESTEP)  # Wait 1 step to allow save

        print("[TRAIN] Resetting simulation now.")
        supervisor.simulationReset()
        supervisor.worldReload()
