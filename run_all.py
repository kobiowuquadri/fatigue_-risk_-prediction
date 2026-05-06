"""
Run All Steps - Complete Project
Runs all 5 steps sequentially
"""

import sys
import subprocess
from pathlib import Path
import time

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def run_script(script_path, step_name):
    print_header(f"Running {step_name}")
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            capture_output=False,
            text=True
        )
        
        print(f"\n {step_name} completed!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n Error in {step_name}")
        print(f"Error: {e}")
        return False
    except Exception as e:
        print(f"\n Unexpected error in {step_name}: {e}")
        return False

def main():
    print_header("FATIGUE PREDICTION SYSTEM - FULL PIPELINE")
    print("This will run all 5 steps sequentially.")
    print("Estimated time: 10-15 minutes\n")
    
    # Check dataset
    data_file = Path('data/wearables_health_6mo_daily.csv')
    if not data_file.exists():
        print(f" ERROR: Dataset not found at {data_file}")
        print("Please place your CSV file in the 'data' folder")
        return
    
    print(f" Dataset found at {data_file}\n")
    
    response = input("Proceed with full pipeline? (y/n): ")
    if response.lower() != 'y':
        print("Pipeline cancelled.")
        return
    
    start_time = time.time()
    
    steps = [
        ('scripts/exploration.py', 'Step 1: Data Exploration'),
        ('scripts/target_creation.py', 'Step 2: Target Creation'),
        ('scripts/preprocessing.py', 'Step 3: Preprocessing'),
        ('scripts/neural_network.py', 'Step 4: Neural Network Training'),
        ('scripts/evaluation.py', 'Step 5: Model Evaluation'),
    ]
    
    completed = 0
    for script_path, step_name in steps:
        if not run_script(script_path, step_name):
            print(f"\n Pipeline stopped at {step_name}")
            break
        completed += 1
        time.sleep(1)
    
    duration = time.time() - start_time
    
    print_header("PIPELINE SUMMARY")
    print(f"Completed: {completed}/{len(steps)} steps")
    print(f"Total time: {duration/60:.1f} minutes")
    
    if completed == len(steps):
        print("\n SUCCESS! All steps completed!")
        print("\nGenerated files in 'outputs/' folder:")
        print("   Preprocessed data (.npy files)")
        print("   Trained model (.keras file)")
        print("   Visualizations (.png files)")
        print("   Evaluation results (.pkl files)")
    else:
        print("\n  Pipeline incomplete")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()