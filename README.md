



# Lerobot Inverse Kinematics

Cartesian shape tracing with the LeRobot SO-101 arm, in MuJoCo and on the real robot.

## Team members

Vasista Kodumagulla <br>
Emma Tervola <br>
Sara Turja

## Brief project description

The project is carried out on the LeRobot SO-101, a low-cost, open-source robotic
arm developed by TheRobotStudio in collaboration with Hugging Face. Five revolute
joints (shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll) position
and orient the gripper, and a sixth motor opens and closes the gripper jaw.

The objective is an inverse-kinematics-based Cartesian control system that moves the
end effector along desired paths. It combines the main concepts of the course
Introduction to Robotic Manipulation: forward and inverse kinematics, the manipulator
Jacobian, numerical optimization, joint-limit handling, trajectory generation and
robot control.

The arm traces a square, rectangle, triangle, circle or a 3D waypoint path, and can learn from its own tracking error between runs.

![Circle, square, triangle and rectangle traced by the real robot in the vertical plane](results/figures/robot_vertical.png)

*Shapes traced by the real SO-101 in the vertical plane. All four runs use the
learned correction.*

![3D waypoint path traced by the real robot, with x, y and z over time](results/figures/robot_waypoints.png)

*The 3D waypoint path traced by the real SO-101 with the learned correction. Left: the path
in space. Right: each coordinate over time.*

### How it works

1. **Trajectory** (`trajectory.py`): the shape becomes a smooth Cartesian path with quintic
   time scaling, so the motion starts and stops with zero velocity.
2. **Inverse kinematics** (`planner.py`): damped least squares solves every sample of the
   path (50 per second), starting each time from the previous solution. Only the position
   is controlled; the gripper orientation is free.
3. **Safety checks** (`planner.py`): the whole plan is checked before anything moves.
4. **Execution**: the joint targets are streamed to MuJoCo or to the servos, and the
   measured motion is compared with the desired path.

Positions use frame {0}, which lies on the table directly below the shoulder-pan axis:
x forward, y left, z up.

### Motion sequence

Every run on the real robot follows the same sequence:

**rest pose → zero pose → start of the shape → shape → ready pose → rest pose**

| Stage | What the arm does |
|---|---|
| 1. Move to zero | Moves from its current pose, normally the rest pose, to the zero pose and waits 0.5 s |
| 2. Approach | Moves from the zero pose to the first point of the shape and waits 0.5 s |
| 3. Shape | Traces the shape, pausing 0.3 s at each corner or waypoint, then waits 0.5 s at the end |
| 4. Retreat | Moves away from the shape to the ready pose |
| 5. Fold to rest | Folds back to the rest pose, where the motors hold it |

The three fixed poses, as joint angles in degrees:

| Pose | Pan | Lift | Elbow | Wrist flex | Wrist roll | Description |
|---|---|---|---|---|---|---|
| Rest | 0 | -100 | 90 | 65 | 0 | Arm folded |
| Zero | 0 | 0 | 0 | 0 | 0 | All joints at zero ("L" pose); the shape plan starts here |
| Ready | 0 | -30 | 40 | 55 | 0 | Arm in front of the robot; also the first guess for the inverse kinematics |

Only the shape itself is a Cartesian path solved with inverse kinematics. The other stages
are smooth joint-space moves, so the tool does not follow a straight line during them. They
are limited to 20°/s (stages 1 and 5) and 30°/s (stages 2 and 4). The tracking error is
measured on the shape only.

The simulation skips the zero pose: it starts at rest, goes straight to the shape and ends
in the ready pose.

## Demo videos

<!--
HOW TO ADD A VIDEO
1. Open this README on GitHub (branch main) and click the pencil icon.
2. Drag the .mp4 file into the editor, on the empty line under the right heading.
   GitHub uploads it and inserts a link (https://github.com/user-attachments/assets/...).
3. Keep that link alone on its own line, with an empty line above and below, so that it
   shows as a player. Then commit.
Size limit: 10 MB per video on a free GitHub plan. For longer videos, upload to YouTube and use
   [![Title](https://img.youtube.com/vi/VIDEO_ID/hqdefault.jpg)](https://youtu.be/VIDEO_ID)
-->

### Robot shape tracing on the table in a horizontal plane:
https://github.com/user-attachments/assets/74688bf3-e7c5-439f-875b-d1284975049d



### Robotic action using AI voice-based commands:

The same shapes can be started by voice with `src/voice/voice_control.py`.

**How it works**

1. The microphone audio goes to [Vosk](https://alphacephei.com/vosk/), a speech recognition
   model that runs offline on the computer.
2. Vosk listens only for the command words below, so ordinary conversation is mostly ignored.
3. The words select the shape, the plane and learning. Nothing moves until you say **"go"**.
4. The program then runs `hardware/run_shapes_robot.py` with those settings. The planning,
   safety checks and [motion sequence](#motion-sequence) are the same as from the command line.

**Run**

Install the project first, including step 5 of the
[installation instructions](#installationsetup-instructions), and step 4 for the real robot.

```
python src/voice/voice_control.py               # dry run, the robot does not move
python src/voice/voice_control.py --sim         # MuJoCo viewer
python src/voice/voice_control.py --execute     # real robot
```

Add `--keyboard` to type the words instead of speaking; this needs neither the microphone nor
the Vosk model. For the real robot, also pass `--port` and `--id` if yours differ from the
defaults. Other options, such as `--circle-time`, are passed on to `run_shapes_robot.py`
(not with `--sim`).

**Voice commands**

| Say | Action |
|---|---|
| "circle", "square", "triangle", "rectangle" | Choose the shape |
| "path" | Choose the 3D waypoint path |
| "all" | Choose square, rectangle, triangle and circle, one after the other |
| "vertical", "horizontal", "table" | Choose the plane (`vertical` at the start) |
| "learn on", "learn off" | Turn the learned correction on or off (off at the start) |
| "go" | Start the chosen shape |
| "stop" | Before "go": cancel the choice. During a shape: stop, and the arm folds to rest |
| "rest" | Move to the rest pose (real robot only) |
| "quit" | End the program, after the current shape if one is running |

Commands can be combined, for example **"circle table go"**. The plane and learning settings
are kept for the next shape, but the shape must be chosen again each time. While the arm is
moving, only "stop" and "quit" are accepted.

> **Warning:** "stop" depends on the microphone and on the word being recognised. It is not an
> emergency stop, so keep a hand on the power switch. With `--sim`, "stop" does not interrupt
> the current shape; it only skips the remaining shapes of "all".

**Video**

https://github.com/user-attachments/assets/8fab29e9-7113-4c86-b4fb-9cf8ae847279

## Installation/setup instructions

Instructions for assembling and calibrating the SO-101 are at
https://huggingface.co/docs/lerobot/so101.

You need Git and Python 3.12. Miniforge is recommended for managing the environment.

### 1. Clone the repository

```
git clone https://github.com/VASISHTAKODUMAGULLA/lerobot_ik_project.git
cd lerobot_ik_project
```

### 2. Create and activate a conda environment

```
conda create -n lerobot python=3.12 -y
conda activate lerobot
```

### 3. Install the dependencies

```
pip install -r requirements.txt
```

This is enough for the simulation, the tests and the dry run. The next two steps are only
needed for the real robot and for voice control.

### 4. Set up the real robot

Install LeRobot with Feetech servo support:

```
pip install "lerobot[feetech]"
```

Copy your LeRobot calibration file to `calibration_files/<robot-id>.json`. The scripts
default to `--port COM6 --id kittu_lerobot`; pass your own values if they differ.

### 5. Set up voice control

Install the speech recognition and microphone packages:

```
pip install vosk sounddevice
```

Download [vosk-model-small-en-us-0.15.zip](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip)
and unzip it into `models/` in the repository root (create the folder if needed), so that
the folder `models/vosk-model-small-en-us-0.15/` exists.

## Instructions for running the MuJoCo simulation

Run the simulation before trying anything on the real robot. Run all commands from the
repository root.

```
python sim/run_shapes_mujoco.py --shape circle --plane vertical --viewer
python sim/run_shapes_mujoco.py --shape all --plane table
```

| Option | Values | Default |
|---|---|---|
| `--shape` | `square`, `rectangle`, `triangle`, `circle`, `waypoints`, `all` | `all` |
| `--plane` | `vertical`, `horizontal`, `table` | `vertical` |
| `--segment-time` | seconds per straight edge | 3 |
| `--circle-time` | seconds for the circle | 12 |
| `--viewer` | show the motion live | off |

The script prints the tracking error and saves a plot for each shape in `results/`.

The planes are set at the bottom of `src/trajectory.py`:

| Plane | Position |
|---|---|
| `vertical` | upright, 22 cm in front of the robot, centred 20 cm above the table |
| `horizontal` | flat, 12 cm above the table |
| `table` | flat, 3 cm above the table |

`waypoints` is a fixed 3D path, so `--plane` does not change it. The tool moves in straight
lines through six points and ends where it started, which takes about 16 s with the default
timing:

| Waypoint | x [mm] | y [mm] | z [mm] |
|---|---|---|---|
| P1 | 220 | 0 | 150 |
| P2 | 250 | 60 | 120 |
| P3 | 180 | 80 | 200 |
| P4 | 160 | -40 | 180 |
| P5 | 260 | -70 | 100 |
| P6 (same as P1) | 220 | 0 | 150 |

To trace your own path, change `DEMO_WAYPOINTS` in `src/trajectory.py` (in metres).

### Tests

```
python tests/test_fk.py model_files/scene.xml
python tests/test_ik.py
python tests/test_ik_random_500.py
```

`test_fk.py` needs the path to the scene file. To see the computed frames drawn on the
robot model, run `python tests/view_fk.py model_files/scene.xml`.

## Instructions for running the final demonstration

> **Warning:** with `--execute` the arm starts moving immediately, without asking for
> confirmation. Clear the workspace and keep a hand on the power switch.

Complete step 4 of the [installation instructions](#installationsetup-instructions) first.

### 1. Check the robot against the model

```
python hardware/check_robot.py --port COM6 --id kittu_lerobot
```

This prints the joint angles and the computed tool position without commanding any
motion. Compare the position with a ruler measurement. The motors hold their position,
so do not force the arm.

### 2. Dry run

```
python hardware/run_shapes_robot.py --shape circle --plane vertical
```

This plans and checks the motion. The robot does not need to be connected.

### 3. Run on the robot

```
python hardware/run_shapes_robot.py --shape circle --plane vertical --execute
```

The arm moves to its zero pose, traces the shape and folds back to its rest pose (see
[Motion sequence](#motion-sequence)). It can start from any pose, but starting from rest is
recommended. Keep the space around the whole sequence clear, not only around the shape.

The motors stay on afterwards; add `--release` to switch them off. Ctrl+C stops the motion:
the arm holds its position briefly and then folds to rest. A second Ctrl+C stops the
folding as well.

### 4. Improve the accuracy with learning

```
python hardware/run_shapes_robot.py --shape circle --plane vertical --execute --learn
```

The servos lag behind their commands and sag under gravity in nearly the same way every
run. With `--learn`, the script measures this error and corrects the commands of the next
run (iterative learning control). Repeat the command until the printed error stops
falling.

- The correction is stored in `results/ilc_<shape>_<plane>_<rate>hz.npz`.
- It is only applied when `--learn` is given.
- It restarts from zero if the size, position or timing of the shape changes.
- `--learn --reset` deletes it and starts again.

`--p-gain`, `--d-gain` and `--dead-zone` adjust the servos' own position controllers.

### Safety checks

A plan is rejected before the robot moves if, at any point on the shape:

- the inverse kinematics does not converge to within 0.05 mm
- a joint comes within 5° of its limit
- the tool point is below 2 cm, or the wrist is below 6 cm
- a joint would have to move faster than 60°/s

The moves between the poses and the shape are not checked for height or collisions.

While moving, the script aborts if a joint is more than 15° away from its command. The arm
then holds its position briefly and folds to rest.

These height limits apply to the **commanded** path. Without learning, the real arm sags
below it: in our `table` runs, commanded at 30 mm, the tool point dropped to 8–11 mm.
Raise `z` in `TABLE` (`src/trajectory.py`) for the first runs on a new robot.

## Results

| Test | Result |
|---|---|
| Forward kinematics against MuJoCo, 1000 random poses | max error 0.22 mm |
| Inverse kinematics, 500 random reachable targets | 471 solved (94.2 %), no joint-limit violations |
| Simulated tracking, all shapes and planes | RMS error 0.32–0.36 mm, max 0.67 mm |

### Simulation

![Simulated square and its tracking error over time](results/sim_square_vertical.png)

*In MuJoCo the traced square lies on top of the desired one; the error stays below 0.7 mm.*

### Real robot

Learning reduced the RMS tracking error from 12–18 mm to 1–3.5 mm:

| Shape | Plane | RMS without learning | RMS with learning | Max without learning | Max with learning |
|---|---|---|---|---|---|
| Circle | table | 17.0 mm | **1.9 mm** | 26.1 mm | 5.0 mm |
| Square | table | 17.1 mm | **0.9 mm** | 25.5 mm | 2.8 mm |
| Triangle | table | 17.0 mm | **1.2 mm** | 26.1 mm | 4.2 mm |
| Rectangle | table | 18.1 mm | **1.8 mm** | 28.0 mm | 6.8 mm |
| Circle | vertical | 15.1 mm | **2.2 mm** | 23.6 mm | 6.8 mm |
| Square | vertical | 14.7 mm | **2.1 mm** | 26.0 mm | 5.7 mm |
| Triangle | vertical | 12.4 mm | **1.9 mm** | 26.4 mm | 5.6 mm |
| Rectangle | vertical | 16.3 mm | **2.5 mm** | 29.2 mm | 8.5 mm |
| Waypoints | 3D path | 14.2 mm | **3.4 mm** | 28.3 mm | 8.7 mm |

Each new run overwrites the previous log of the same shape and plane in `results/`, so most
of the runs without learning are only in the git history.

The real-robot position is computed from the measured joint angles with our forward
kinematics, so errors in the calibration or the mechanics are not included.

`python results/make_figures.py` redraws the real-robot figures from the latest logs.

## Brief description of the main files

```
lerobot_ik_project/
|-- README.md
|-- requirements.txt              Python dependencies (simulation, tests and dry run)
|
|-- src/
|   |-- forward_kinematics.py     FK from the DH parameters: joint angles -> tool pose
|   |-- jacobian.py               Geometric Jacobian
|   |-- inverse_kinematics.py     Damped least-squares position IK (used by the tests)
|   |-- trajectory.py             Shapes, planes and smooth time scaling
|   |-- planner.py                IK along the path, safety checks, approach and retreat
|   `-- voice/
|       `-- voice_control.py      Starts the shapes by voice (Vosk, offline)
|
|-- sim/
|   |-- run_shapes_mujoco.py      Runs the shapes in MuJoCo
|   `-- so101_mujoco_utils.py     Course utilities for MuJoCo (not used by the demo)
|
|-- hardware/
|   |-- check_robot.py            Compares the robot's readings with the model
|   |-- robot_io.py               Servo communication and the dry-run stand-in
|   |-- run_shapes_robot.py       Final demonstration on the SO-101, with learning
|   `-- so101_utils.py            Course utilities for the servos (used by robot_io.py)
|
|-- tests/
|   |-- test_fk.py                FK against MuJoCo
|   |-- test_ik.py                IK on reachable and unreachable targets
|   |-- test_ik_random_500.py     IK on 500 random targets
|   `-- view_fk.py                Draws the computed frames on the model
|
|-- calibration_files/            Robot calibration (one file per robot)
|-- model_files/                  MuJoCo model and meshes of the SO-101
`-- results/                      Plots, logs (CSV) and learned corrections (NPZ)
    |-- make_figures.py           Draws the README figures from the logs
    `-- figures/                  README figures
```
