# 🚁 FireSwarm SITL — Project 1: Autonomous Waypoint Flight

Simulated quadrotor (PX4 x500) autonomously flying a square path using MAVSDK-Python inside Gazebo.

## 🛠️ Stack
- PX4 SITL v1.17 (Software In The Loop)
- Gazebo Harmonic (gz-sim 8)
- MAVSDK-Python
- ROS2 Jazzy
- Ubuntu 24.04 (WSL2 on Windows)

## 🎯 What it does
1. Connects to PX4 SITL via MAVLink (UDP)
2. Waits for GPS lock and healthy EKF2
3. Arms the drone and takes off to 10m
4. Flies 4 waypoints in a square pattern
5. Returns and lands autonomously

## 📊 Results
- ✅ Drone arms, takes off, flies 4 waypoints, lands autonomously
- ✅ MAVLink telemetry streamed via MAVSDK
- ✅ Zero crashes across 5+ test runs
- ✅ Full Gazebo 3D visualization

## 🚀 How to run

### Prerequisites
- Ubuntu 24.04 (or WSL2)
- PX4 Autopilot cloned and built
- MAVSDK-Python installed

### Step 1 — Start PX4 SITL + Gazebo
```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

### Step 2 — Run the flight script
```bash
python3 fly_square.py
```

## 📁 Project Structure

## 🔗 Part of FireSwarm UAV Project
This is **Project 1** of a larger 3-drone swarm system for autonomous
fire suppression in urban high-rise environments.

| Project | Description | Status |
|---|---|---|
| Project 1 | PX4 SITL waypoint flight | ✅ Done |
| Project 2 | Fire detection CNN on drone feed | 🔄 In progress |
| Project 3 | 2-UAV swarm coordinator | 📅 Planned |

## 👤 Author
**Debarghya Mandal** — Pre-final year engineering student  
Kolkata, India
