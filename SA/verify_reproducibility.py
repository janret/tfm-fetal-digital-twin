import os
import shutil
import hashlib
import subprocess
import sys
from pathlib import Path

def run_sa(output_dir, seed=42):
    print(f"Running SA with seed {seed} -> {output_dir}")
    cmd = [
        "python3", "SA/run_refined_sa.py",
        "--quick",
        "--cores", "2",
        "--output", output_dir,
        "--seed", str(seed)
    ]
    subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parent.parent))

def get_file_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def verify():
    dir1 = "SA_results_test_1"
    dir2 = "SA_results_test_2"
    
    # Cleanup
    if os.path.exists(dir1): shutil.rmtree(dir1)
    if os.path.exists(dir2): shutil.rmtree(dir2)
    
    # Run 1
    run_sa(dir1, seed=12345)
    
    # Run 2
    run_sa(dir2, seed=12345)
    
    # Compare
    files_to_check = ["X_morris_final.npy", "Y_morris_final.csv", "X_sobol.npy"]
    
    success = True
    for fname in files_to_check:
        p1 = os.path.join(dir1, fname)
        p2 = os.path.join(dir2, fname)
        
        if not os.path.exists(p1) or not os.path.exists(p2):
            print(f"❌ Missing file: {fname}")
            success = False
            continue
            
        h1 = get_file_hash(p1)
        h2 = get_file_hash(p2)
        
        if h1 == h2:
            print(f"✅ {fname} matches ({h1})")
        else:
            print(f"❌ {fname} MISMATCH")
            print(f"   Run 1: {h1}")
            print(f"   Run 2: {h2}")
            success = False
            
    if success:
        print("\n🎉 REPRODUCIBILITY VERIFIED!")
    else:
        print("\nfailed reproducibility check.")
        sys.exit(1)

if __name__ == "__main__":
    verify()
