"""Execute the same full-log protocol with the bridge/parity certificate backend."""
import argparse
from pathlib import Path
import experiment
from twice_fast import solve_twice

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    experiment.solve_twice = solve_twice
    experiment.run(args.input,args.output)
