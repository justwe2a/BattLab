"""Independently recompute one M2-A predictions file, with no model imports."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.metrics import recompute

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('predictions',type=Path)
    args=parser.parse_args()
    print(json.dumps(recompute(args.predictions),ensure_ascii=False,indent=2))
