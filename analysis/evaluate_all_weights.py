#!/usr/bin/env python3

import os
import subprocess
import sys

# Configuration
config_file = "plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py"
work_dir = "work_dirs/two_phase_clip_lidar_radar_cam"
python_executable = "/home/guanrunwei/anaconda3/envs/futr3d/bin/python"
test_script = "tools/test.py"

# Get all .pth files in the work directory
pth_files = []
for file in os.listdir(work_dir):
    if file.endswith(".pth"):
        pth_files.append(file)

# Sort the files to process them in order
pth_files.sort()

print(f"Found {len(pth_files)} weight files to evaluate:")
for file in pth_files:
    print(f"  - {file}")

# Run evaluation for each weight file
for i, pth_file in enumerate(pth_files):
    print(f"\n[{i+1}/{len(pth_files)}] Evaluating {pth_file}...")
    
    # Construct the full path to the weight file
    weight_path = os.path.join(work_dir, pth_file)
    
    # Run the test command
    cmd = [
        python_executable,
        test_script,
        config_file,
        weight_path,
        "--eval", "bbox"
    ]
    
    try:
        result = subprocess.run(cmd, cwd="/home/guanrunwei/project_from_jdt3d/talk2sensors", 
                              capture_output=True, text=True, timeout=7200)  # 2 hours timeout
        
        if result.returncode == 0:
            print(f"✓ Successfully evaluated {pth_file}")
            # Save the output to a log file
            with open(f"{work_dir}/{pth_file.replace('.pth', '_eval_results.txt')}", "w") as f:
                f.write(result.stdout)
        else:
            print(f"✗ Failed to evaluate {pth_file}")
            print(f"Error: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print(f"✗ Evaluation of {pth_file} timed out")
    except Exception as e:
        print(f"✗ Error evaluating {pth_file}: {str(e)}")

print("\nEvaluation completed!")