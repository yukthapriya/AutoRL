#!/usr/bin/env python3
"""
RoboAgent Setup Script
Run this once: python3 setup.py
"""

import os
import sys
import subprocess
import shutil


def run(cmd, check=True):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and result.returncode != 0:
        print(f"  ERROR: {result.stderr.strip()}")
        return False
    return True


def main():
    print("""
╔══════════════════════════════════════════╗
║     🤖 RoboAgent Setup                  ║
╚══════════════════════════════════════════╝
""")

    # Step 1: .env
    print("📋 Step 1: Setting up .env file...")
    if not os.path.exists(".env"):
        shutil.copy(".env.example", ".env")
        print("  Created .env from .env.example")
        print("  ⚠️  Open .env and add your ANTHROPIC_API_KEY before running!")
    else:
        print("  .env already exists ✅")

    # Step 2: Virtual env check
    print("\n🐍 Step 2: Checking Python environment...")
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    if in_venv:
        print("  Virtual environment active ✅")
    else:
        print("  ⚠️  Not in a virtual environment. Run:")
        print("     python3 -m venv venv && source venv/bin/activate")

    # Step 3: Upgrade pip FIRST, then install
    print("\n📦 Step 3: Upgrading pip then installing dependencies...")
    run(f"{sys.executable} -m pip install --upgrade pip -q", check=False)
    ok = run(f"{sys.executable} -m pip install -r requirements.txt -q")
    if ok:
        print("  Dependencies installed ✅")
    else:
        print(f"  ⚠️  Try manually: {sys.executable} -m pip install -r requirements.txt")

    # Step 4: Directories
    print("\n📁 Step 4: Creating project directories...")
    for d in ["experiments", "experiments/videos", "experiments/models",
              "experiments/reports", "logs", "configs/snapshots"]:
        os.makedirs(d, exist_ok=True)
    print("  Directories created ✅")

    # Step 5: Unit tests
    print("\n🧪 Step 5: Running unit tests...")
    subprocess.run(f"{sys.executable} tests/eval_trajectory.py --unit", shell=True)

    print("""
╔══════════════════════════════════════════════════════╗
║  ✅ Setup Complete!                                  ║
╠══════════════════════════════════════════════════════╣
║  1. Add your API key to .env                         ║
║  2. python3 main.py --demo                           ║
║  3. python3 -m streamlit run dashboard/app.py        ║
╚══════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
