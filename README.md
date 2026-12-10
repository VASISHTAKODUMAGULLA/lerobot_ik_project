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
jaw. Its low cost and open hardware make it well suited for teaching, but also
introduce realistic challenges such as limited joint ranges, link offsets that do
not follow the visible shape of the parts, and calibration uncertainty.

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

```
python simulation/mujoco_demo.py
```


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


The forward kinematics of the robot were implemented in python in file "forward\_kinematics.py". It's validation is done in "test_fk.py"


The inverse kinematics of the robot were implemented in python in file "inverse\_kinematics.py". It's validation is done in "test_ik.py"

