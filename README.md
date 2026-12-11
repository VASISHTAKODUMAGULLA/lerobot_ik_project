# Lerobot Inverse Kinematics

## Team members

Vasishta Kodumagulla <br>
Emma Tervola <br>
Sara Turja

## Brief project description

The project is carried out on the LeRobot SO-101, a low-cost, open-source robotic
arm developed by TheRobotStudio in collaboration with Hugging Face. It has five
revolute joints (shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll)
position and orient the gripper, and the sixth motor opens and closes the gripper
jaw. 

The objective of the project is to develop an inverse-kinematics-based Cartesian
control system that moves the end effector of the SO-101 to desired positions or
poses. Achieving this requires combining the main concepts of the course
Introduction to Robotic Manipulation: forward and inverse kinematics, the
manipulator Jacobian, numerical optimization, joint-limit handling, singularity
awareness, trajectory generation and robot control.



## Installation/setup instructions

This project was implemented for the Lerobot SO-101. Instructions for assembling and calibrating it can be found at https://huggingface.co/docs/lerobot/so101. 

The project was implemented in an environment built with the course so-101 setup instructions. Requirements include Python 3.12 and Git. Miniforge is recommended for managing the environment.

### 1. Clone the repository
```
git clone <repository-url>
cd lerobot_ik_project
```

### 2. Create and activate a conda environment (Miniforge)
```
conda create -n lerobot_ik python=3.12 -y
conda activate lerobot_ik
```

### 3. Install dependencies (NumPy, SciPy, matplotlib, MuJoCo)
```pip install -r requirements.txt```



## Instructions for running the MuJoCo simulation

You should run the simulations before testing code on the actual robot to avoid breaking it. 

You can run a mujoco simulation of your chosen trajectory by specifiying the path. 

i.e.
```
python simulation/mujoco_demo.py --shape triangle --viewer
```

This should open the mujoco viewer and the simulation will start automatically. Once the simulation ends the program will terminate. 

### unit tests

Induvidual unit tests for the forward and inverse kinematics can be run with 

```
python simulation/test_fk.py
```

and 
```
python simulation/test_ik.py
```


## Instructions for running the final demonstration


## Brief description of the main files

```
lerobot_ik_project/
|-- README.md                   
|-- requirements.txt            Python dependencies
|
|-- src/
|   |-- forward_kinematics.py   FK: joint angles -> end-effector pose T0e = f(q)
|   |-- jacobian.py             Manipulator Jacobian
|   |-- inverse_kinematics.py   Damped least-squares IK with joint limits and singularity handling
|   |-- trajectory.py           Cartesian path generation (shapes/waypoints) and smooth time scaling
|   `-- robot_control.py        Control loop, step limiting, model-to-motor conversion
|
|-- simulation/
|   `-- mujoco_demo.py          Runs and logs the Cartesian tracking demo in MuJoCo
|
|-- hardware/
|   `-- lerobot_demo.py         Runs the final demonstration on the physical SO-101
|
|-- tests/
|   |-- test_fk.py              Validates FK on several configurations
|   `-- test_ik.py              Checks IK convergence, joint limits, and failure cases
|
`-- results/
    |-- figures/                Plots used in the report
```