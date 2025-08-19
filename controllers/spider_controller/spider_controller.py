# spider_controller

# === Imports ===
from controller import Robot
import numpy as np
import math
import ast
import json
import os
import atexit
import time
import pickle

# === Constants ===
TIMESTEP = 32  # Webots simulation step in ms
NUM_LEGS = 8
JOINTS_PER_LEG = 4
LINK_LENGTHS = [0.095, 0.172, 0.306]  # Leg segment lengths
DEFAULT_TARGET = np.array([0.3, -0.15, 0])  # Default foot target position in body frame
ARC_HEIGHT = 0.15  # Foot lift height for stepping
STEP_DURATION = 2.0  # Time per gait step
MOTOR_VELOCITY = 1.0
IDEAL_SPEED = 0.2 # m/s
IDEAL_DISTANCE_TRAVELED = 46 # meters (sum of command distances)
N_STEPS = IDEAL_DISTANCE_TRAVELED / (IDEAL_SPEED * STEP_DURATION)
IDEAL_STEP_DISTANCE = IDEAL_DISTANCE_TRAVELED / N_STEPS

# Reward Constants
ALIGNMENT_WEIGHT = 1.0 # Impact of Alignment on reward
SPEED_WEIGHT = 0.4 # Impact of Speed on reward
STABILITY_WEIGHT = 0.4 # Impact of Stability on reward
GAIT_MATCH_WEIGHT  = 1.0 # Impact of FSRs on reward
DISTANCE_WEIGHT = 1.0 # Impact of Total Distance Traveled on reward

# Commands
POSITION_TOLERANCE = 1  # meters
ANGLE_TOLERANCE_DEG = 30.0 # degrees
TURN_COMPLETE_TOLERANCE_DEG = 5.0 # degrees
commands = [
    {"target": [ 4.3, -5.7,  0.0]},
    {"target": [-7.0, -5.7,  1.0]},
    {"target": [-7.0,  6.0,  1.0]},
    {"target": [ 4.3,  6.0,  0.0]},
]
current_command_idx = 0

# Action space sampling ranges for each axis (X, Y, Z)
OFFSET_RANGE_X = (-0.05, 0.05, 0.01)
OFFSET_RANGE_Y = (-0.02, 0.02, 0.02)
OFFSET_RANGE_Z = (-0.20, 0.20, 0.05)

# Constraints for foot target position (in body frame)
TARGET_BOUNDS = {
    'x': (0.2, 0.4),
    'y': (-0.1, -0.2),
    'z': (-0.3, 0.30)
}

# FSR Bucketing Function
def bucketize_fsr(value):
    # Snap to nearest of: 0.0, 0.25, 0.5, 0.75, 1.0
    return round(min(1.0, max(0.0, value)) * 4) / 4.0

# === Q-Learning State Extraction ===
def extract_state(sensor_data, leg_id):
    heading = np.array(sensor_data.get("heading", [0, 0, 0]))
    desired = np.array(sensor_data.get("desired_heading", [1, 0, 0]))

    # Alignment Calculation
    heading_norm = heading / np.linalg.norm(heading)
    desired_norm = desired / np.linalg.norm(desired)
    alignment = round(np.dot(heading_norm, desired_norm), 1)

    # Other state components
    speed_bin = round(sensor_data.get("speed", 0.0), 2)
    stability_bin = round(sensor_data.get("stability", 0.0), 1)

    # Group A (legs 0, 2, 1, 3) and Group B (legs 7, 5, 6, 4)
    # One FSR group per leg
    fsr = sensor_data.get("fsr", [0]*NUM_LEGS)
    LEG_GROUP_MAP = {
        0: (fsr[0] + fsr[2]) / 2,
        2: (fsr[0] + fsr[2]) / 2,
        1: (fsr[1] + fsr[3]) / 2,
        3: (fsr[1] + fsr[3]) / 2,
        5: (fsr[7] + fsr[5]) / 2,
        7: (fsr[7] + fsr[5]) / 2,
        4: (fsr[6] + fsr[4]) / 2,
        6: (fsr[6] + fsr[4]) / 2
    }

    local_fsr = bucketize_fsr(LEG_GROUP_MAP[leg_id])

    return (local_fsr, speed_bin, stability_bin, alignment)

# === Q-Learning Agent for individual legs ===
class QLearningAgent:
    def __init__(self, leg_id):
        self.leg_id = leg_id
        self.alpha = 0.4  # Learning rate
        self.gamma = 0.9  # Discount factor
        self.epsilon = 0.7  # Exploration rate
        self.min_alpha = 0.05
        self.min_epsilon = 0.05
        self.decay_rate = 0.999  # Decay per step
        self.q_table = {}
        self.reward_history = []
        self.current_action = None  # Store chosen action for current gait phase

        # Discretized action space: list of 3D offsets
        x_vals = np.arange(*OFFSET_RANGE_X).round(3).tolist()
        y_vals = np.arange(*OFFSET_RANGE_Y).round(3).tolist()
        z_vals = np.arange(*OFFSET_RANGE_Z).round(3).tolist()
        self.action_space = [
            (x, y, z) 
            for x in x_vals 
            for y in y_vals 
            for z in z_vals 
            if (x, y, z) != (0, 0, 0)
        ]

        # File paths for saving/loading
        self.file_path = f"q_table_leg{self.leg_id}.json"
        self.rewards_path = f"rewards_leg{self.leg_id}.json"
        self.load()

    def get_action(self, state):
        # ε-greedy policy for action selection
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.action_space}
        if np.random.rand() < self.epsilon:
            return self._random_action()  # Explore
        return self._best_action(state)   # Exploit

    def choose_action_for_phase(self, state):
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.action_space}
        if np.random.rand() < self.epsilon:
            self.current_action = self._random_action()
        else:
            self.current_action = self._best_action(state)
        return self.current_action

    def get_committed_action(self):
        return self.current_action

    def _best_action(self, state):
        return max(self.q_table[state], key=self.q_table[state].get)

    def _random_action(self):
        return self.action_space[np.random.randint(len(self.action_space))]

    def update(self, state, action_vec, reward, next_state):
        # Q-table update rule
        action = tuple(np.round(action_vec, 3))
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.action_space}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in self.action_space}
        max_next_q = max(self.q_table[next_state].values())
        current_q = self.q_table[state].get(action, 0.0)
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state][action] = new_q

        self.reward_history.append((time.time(), reward))

        # Apply decay to learning and exploration rates
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay_rate)
        self.alpha = max(self.min_alpha, self.alpha * self.decay_rate)

    def save(self):
        try:
            # Filter to only states with at least one non-zero Q-value
            cleaned_q_table = {
                state: {a: q for a, q in actions.items() if abs(q) > 1e-6}
                for state, actions in self.q_table.items()
                if any(abs(q) > 1e-6 for q in actions.values())
            }

            with open(self.file_path, 'wb') as f:
                pickle.dump(cleaned_q_table, f, protocol=pickle.HIGHEST_PROTOCOL)

            with open(self.rewards_path, 'wb') as f:
                pickle.dump(self.reward_history, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"[QL AGENT {self.leg_id}] Failed to save: {e}")

    def load(self):
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'rb') as f:
                    self.q_table = pickle.load(f)
                print(f"[QL AGENT {self.leg_id}] Q-table loaded.")
            except Exception as e:
                print(f"[QL AGENT {self.leg_id}] Failed to load Q-table: {e}")

        if os.path.exists(self.rewards_path):
            try:
                with open(self.rewards_path, 'rb') as f:
                    self.reward_history = pickle.load(f)
                print(f"[QL AGENT {self.leg_id}] Reward history loaded.")
            except Exception as e:
                print(f"[QL AGENT {self.leg_id}] Failed to load rewards: {e}")

# Compute Desired Heading

def compute_desired_heading(current_pos, target_pos):
    dx = target_pos[0] - current_pos[0]  # X
    dy = target_pos[1] - current_pos[1]  # Y
    vec = np.array([dx, dy])
    norm = np.linalg.norm(vec)
    return (vec / norm) if norm != 0 else np.array([1.0, 0.0])

# === Webots Device Initialization ===
robot = Robot()
save_receiver = robot.getDevice("save_signal_receiver")
save_receiver.setChannel(5)
save_receiver.enable(TIMESTEP)

# === Additions for Local Sensor Handling ===
gyro = robot.getDevice("gyro_body")
compass = robot.getDevice("compass")
gps = robot.getDevice("gps")

gyro.enable(TIMESTEP)
compass.enable(TIMESTEP)
gps.enable(TIMESTEP)

fsr_devices = [robot.getDevice(f"fsr_leg_{i+1}") for i in range(NUM_LEGS)]
for fsr in fsr_devices:
    fsr.enable(TIMESTEP)

# Initialize motor and sensor arrays
motors = [[] for _ in range(NUM_LEGS)]
#sensors = [[] for _ in range(NUM_LEGS)]
for leg_index in range(NUM_LEGS):
    for joint_index in range(JOINTS_PER_LEG):
        joint_suffix = "joint" if joint_index == 0 else f"joint{joint_index + 1}"
        motor = robot.getDevice(f"leg{leg_index + 1}_{joint_suffix}_motor")
        #sensor = robot.getDevice(f"leg{leg_index + 1}_{joint_suffix}_sensor")
        if motor: #and sensor:
            motor.setVelocity(MOTOR_VELOCITY)
            #sensor.enable(TIMESTEP)
            motors[leg_index].append(motor)
            #sensors[leg_index].append(sensor)

# === Inverse Kinematics with Hip Stability Guard ===
def inverse_kinematics(x, y, z, l1, l2, l3, leg_index=None):
    try:
        # === Joint 1: Yaw about Y-axis (X-Z plane) ===
        theta1 = np.arctan2(z, x)  # leg points toward target in X-Z

        # === Rotate target into leg's local X-Y plane ===
        x_prime = np.cos(theta1) * x + np.sin(theta1) * z
        y_prime = y

        # === Subtract L1 offset to find start of planar arm ===
        x2D = x_prime - l1
        d = np.sqrt(x2D**2 + y_prime**2)

        if d > l2 + l3:
            raise ValueError("Target out of reach")

        # === Ankle pitch (Joint 4) ===
        cos_theta4 = np.clip((d**2 - l2**2 - l3**2) / (2 * l2 * l3), -1, 1)
        theta4 = -np.arccos(cos_theta4)

        # === Shoulder pitch (Joint 2) ===
        phi = np.arctan2(y_prime, x2D)
        psi = np.arccos(np.clip((l2**2 + d**2 - l3**2) / (2 * l2 * d), -1, 1))
        theta2 = phi + psi

        theta3 = 0.0  # not used

        return [theta1, theta2, theta3, theta4]

    except Exception as e:
        if leg_index is not None:
            print(f"[IK ERROR] Leg {leg_index}: {e}")
        else:
            print(f"[IK ERROR]: {e}")
        return [0.0, 0.01, 0.0, 0.0]

# Initialize Q-learning agents and register save on exit
agents = [QLearningAgent(i) for i in range(NUM_LEGS)]
def save_all_agents():
    for agent in agents:
        agent.save()
atexit.register(save_all_agents)

# === Persistent gait state ===
leg_substep_phase = [0 for _ in range(NUM_LEGS)]     # Current substep phase (0 or 1)
prev_leg_targets = [np.copy(DEFAULT_TARGET) for _ in range(NUM_LEGS)]  # Last known foot targets
new_leg_targets = [np.copy(DEFAULT_TARGET) for _ in range(NUM_LEGS)]  # Next foot targets
chosen_actions = {i: (0.3, -0.15, 0, 1) for i in range(NUM_LEGS)}  # Start with no offset, arc up# Active actions for interpolation
per_leg_states = [None for _ in range(NUM_LEGS)]     # States used for Q-learning updates

t = 0.0
current_swing_index = 0

SWING_GROUPS = [
    [0, 6],
    [2, 4],
    [1, 7],
    [5, 3]
]

speed = 0.0
last_gps_position = gps.getValues()
total_distance = 0.0

# === Per-Leg Gait Timers ===
swing_indices = [None for _ in range(NUM_LEGS)]   # Maps leg to its SWING_GROUP index

for group_idx, group in enumerate(SWING_GROUPS):
    for leg_id in group:
        swing_indices[leg_id] = group_idx

# === Arc Calculation ===
def generate_foot_arc(start, end, phase, height):
    mid = 0.5 * (start + end)
    mid[1] += height  # Add arc height at midpoint (Y axis)
    
    # Quadratic Bezier interpolation
    a = (1 - phase) ** 2
    b = 2 * (1 - phase) * phase
    c = phase ** 2

    return a * start + b * mid + c * end

# === Main Control Loop ===
while robot.step(TIMESTEP) != -1:
    # Handle save signal
    if save_receiver.getQueueLength() > 0:
        try:
            msg = save_receiver.getString()
            save_receiver.nextPacket()
            if msg == "SAVE":
                print("[SPIDER] Save signal received. Saving Q-tables...")
                save_all_agents()
        except Exception as e:
            print("[SPIDER ERROR] Failed to process save signal:", e)
        continue

    try:
        # === Sensor Handling Logic ===
        gx, gy, gz = gyro.getValues()
        cx, cy, cz = compass.getValues()
        current_position = gps.getValues()

        # Calculate Heading
        heading_vector = [cx, 0.0, cz]
        heading_norm = np.linalg.norm(heading_vector)
        heading_vector = (np.array(heading_vector) / heading_norm).tolist() if heading_norm != 0 else [1.0, 0.0, 0.0]

        # Calculate Speed
        timestep_sec = TIMESTEP / 1000.0
        delta_pos = np.array(current_position) - np.array(last_gps_position)
        speed = np.linalg.norm(delta_pos) / timestep_sec

        # Calculate Distance
        step_distance = np.linalg.norm(delta_pos)
        total_distance += step_distance

        last_gps_position = current_position

        # Calculate Stability
        angular_magnitude = math.sqrt(gx**2 + gy**2 + 0.25 * gz**2)
        stability_score = 1.0 / (1.0 + angular_magnitude)

        fsr_values = [fsr.getValue() for fsr in fsr_devices]

        sensor_data = {
            "heading": heading_vector,
            "fsr": fsr_values,
            "speed": speed,
            "stability": stability_score
        }

        # === Command and Heading Control ===
        target = commands[current_command_idx]["target"]
        dx = target[0] - current_position[0]
        dy = target[1] - current_position[1]
        dist = math.sqrt(dx**2 + dy**2)

        # Compute heading vectors
        heading_vec = np.array(sensor_data["heading"])
        desired_vec = compute_desired_heading(current_position, target)
        sensor_data["desired_heading"] = [desired_vec[0], 0.0, desired_vec[1]]

        # Angular difference
        # Signed angle difference (2D cross product to get sign)
        heading_2d = np.array([heading_vec[0], heading_vec[2]])
        desired_2d = np.array([desired_vec[0], desired_vec[1]])
        heading_norm = heading_2d / np.linalg.norm(heading_2d)
        desired_norm = desired_2d / np.linalg.norm(desired_2d)

        dot = np.dot(heading_norm, desired_norm)
        cross = heading_norm[0] * desired_norm[1] - heading_norm[1] * desired_norm[0]
        angle_diff_rad = math.atan2(cross, dot)
        angle_diff_deg = math.degrees(angle_diff_rad)

        # Determine action mode
        if angle_diff_deg > ANGLE_TOLERANCE_DEG:
            current_mode = "turn_right"
        elif angle_diff_deg < -ANGLE_TOLERANCE_DEG:
            current_mode = "turn_left"
        else:
            current_mode = "forward"

        # Check for goal arrival or turn completion
        if current_mode == "forward" and dist < POSITION_TOLERANCE:
            current_command_idx = (current_command_idx + 1) % len(commands)
        elif current_mode != "forward" and abs(angle_diff_deg) < TURN_COMPLETE_TOLERANCE_DEG:
            current_command_idx = (current_command_idx + 1) % len(commands)

        # === Time and Phase Tracking ===
        dt = TIMESTEP / 1000.0
        t += dt  # (for reward purposes)

        # Update each leg's swing timer
        for leg_id in range(NUM_LEGS):
            group_offset = (STEP_DURATION / len(SWING_GROUPS)) * swing_indices[leg_id]

        for i in range(NUM_LEGS):
            group_offset = (STEP_DURATION / len(SWING_GROUPS)) * swing_indices[i]
            leg_time = (t - group_offset) % STEP_DURATION
            leg_phase = leg_time / STEP_DURATION  # normalized [0,1]
            
            # Check if it's time to trigger a new substep (start of arc up or down)
            substep_phase = int(leg_phase * 2)  # 0 or 1
            if substep_phase != leg_substep_phase[i]:
                leg_substep_phase[i] = substep_phase

                # Save current new target as the base of the next interpolation
                prev_leg_targets[i] = new_leg_targets[i].copy()

                # Choose new action
                state = extract_state(sensor_data, i)
                action = agents[i].choose_action_for_phase(state)
                per_leg_states[i] = state
                chosen_actions[i] = action

                # Compute arc_flag based on z direction
                offset_vec = np.array(action[:3])
                target = DEFAULT_TARGET + offset_vec
                prev_z = prev_leg_targets[i][2]
                target_z = target[2]

                if i < 4:
                    if current_mode == "turn_right":
                        arc_flag = 1 if target_z > prev_z else 0
                    else:
                        arc_flag = 1 if target_z < prev_z else 0
                else:
                    if current_mode == "turn_left":
                        arc_flag = 1 if target_z < prev_z else 0
                    else: 
                        arc_flag = 1 if target_z > prev_z else 0

                # Store arc_flag and target for interpolation
                new_leg_targets[i] = target.copy()               # Save the new target
                chosen_actions[i] = (*offset_vec, arc_flag)

                print(f"[SUBSTEP] Leg {i} | Substep: {substep_phase} | arc_flag: {arc_flag} | z: {prev_z:.3f} → {target_z:.3f}")

            if chosen_actions[i] is None:
                state = extract_state(sensor_data, i)
                action = agents[i].choose_action_for_phase(state)
                chosen_actions[i] = (*action[:3], 1)  # Default arc_flag
                print(f"[SPIDER WARNING] Leg {i} missing action — fallback assigned.")
            else:
                action = chosen_actions[i]

            # Get current target and arc_flag
            action = chosen_actions[i]
            offset_vec = np.array(action[:3])
            arc_flag = action[3]
            target = DEFAULT_TARGET + offset_vec

            interp = generate_foot_arc(prev_leg_targets[i], new_leg_targets[i], leg_phase, ARC_HEIGHT if arc_flag == 1 else -ARC_HEIGHT)

            joint_angles = inverse_kinematics(*interp, *LINK_LENGTHS, i)
            for j in range(JOINTS_PER_LEG):
                motors[i][j].setPosition(joint_angles[j])

        current_swing_legs = SWING_GROUPS[current_swing_index]
        
        if t >= STEP_DURATION:
            heading = np.array(sensor_data.get("heading", [0.0, 0.0, 1.0]))
            desired = np.array(sensor_data.get("desired_heading", [0.0, 0.0, 1.0]))
            heading /= np.linalg.norm(heading) if np.linalg.norm(heading) != 0 else 1.0
            desired /= np.linalg.norm(desired) if np.linalg.norm(desired) != 0 else 1.0

            print(f"[HEADING] Current Heading {heading} | Desired Heading: {desired}")

            angle_diff = np.arccos(np.clip(np.dot(heading, desired), -1.0, 1.0))
            alignment_score = max(0.0, 1.0 - angle_diff / 10.0)

            speed = sensor_data.get("speed", 0.0)
            speed_score = 1.0 if speed >= IDEAL_SPEED else round(speed / IDEAL_SPEED, 2)

            stability_score = sensor_data.get("stability", 0.0)

            # === Gait Contact Matching Score ===
            gait_match_score = 0.0
            for i in range(NUM_LEGS):
                fsr = sensor_data["fsr"][i]
                if chosen_actions[i] is not None:
                    arc = chosen_actions[i][3]
                else:
                    arc = 1  # Default: assume "lift"

                if arc == 0 and fsr > 0.05:
                    gait_match_score += 1.0  # Good grounded push
                elif arc == 1 and fsr < 0.05:
                    gait_match_score += 1.0  # Good lifted leg
            # Normalize to [0, 1]
            gait_match_score /= NUM_LEGS

            distance_score = min(1.0, round(step_distance / IDEAL_STEP_DISTANCE, 2))

            reward_raw = (
                ALIGNMENT_WEIGHT * alignment_score +
                SPEED_WEIGHT * speed_score +
                STABILITY_WEIGHT * stability_score +
                GAIT_MATCH_WEIGHT * gait_match_score +
                DISTANCE_WEIGHT * distance_score
            )

            reward = reward_raw * (5.0 / (ALIGNMENT_WEIGHT + SPEED_WEIGHT + STABILITY_WEIGHT + GAIT_MATCH_WEIGHT + DISTANCE_WEIGHT))
            
            for i in current_swing_legs:
                next_state = extract_state(sensor_data, i)
                if (
                    per_leg_states[i] is not None and
                    chosen_actions[i] is not None
                ):
                    agents[i].update(per_leg_states[i], chosen_actions[i], reward, next_state)
                else:
                    print(f"[SPIDER WARNING] Skipping update for leg {i} — missing state or action.")

            current_swing_index = (current_swing_index + 1) % len(SWING_GROUPS)
            for agent in agents:
                agent.current_action = None

            print(f"[CYCLE COMPLETE] Updating rewards for group {current_swing_index}")

    except Exception as e:
        print("[SPIDER ERROR] Failed to process sensor or control:", e)