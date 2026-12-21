import argparse
import os
import re
from torchrl.envs.utils import ExplorationType

import bots
from evaluation.Analysis import analyse_model

POOLS = [
    bots.BotList("falls_for_bluffs", bots.FALLS_FOR_BLUFFS),
    bots.BotList("normal_knowledge", bots.NORMAL_KNOWLEDGE),
]

def checkpoints(run_dir, final_only):
    if final_only:
        return [("final", os.path.join(run_dir, "final.pt"))]
    found = []
    for name in os.listdir(run_dir):
        match = re.fullmatch(r"batch_(\d+)\.pt", name)
        if match:
            found.append((int(match.group(1)), name))
    return [(f"batch_{batch}", os.path.join(run_dir, name)) for batch, name in sorted(found)]

def sweep(run_dir, out_root, final_only=False, games=1000, seed=42, exploration=ExplorationType.RANDOM):
    run = os.path.basename(os.path.normpath(run_dir))
    for label, path in checkpoints(run_dir, final_only):
        out_dir = os.path.join(out_root, run, label)
        if os.path.exists(os.path.join(out_dir, f"test_6_{POOLS[-1].name}_game.csv")):
            print(f"skipping {run}/{label}, already analysed")
            continue
        print(f"analysing {run}/{label}")
        analyse_model(path, label, POOLS, out_dir, games=games, seed=seed, exploration=exploration)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Run directories in checkpoints/")
    parser.add_argument("--final_only", action="store_true", help="Only analyse final.pt (reference models)")
    parser.add_argument("--games", type=int, default=1000, help="Games per player count per pool")
    parser.add_argument("--deterministic", action="store_true", help="Argmax play instead of sampling")
    parser.add_argument("--out", default="evaluation/finetune_analysis")
    args = parser.parse_args()
    exploration = ExplorationType.DETERMINISTIC if args.deterministic else ExplorationType.RANDOM
    for run in args.runs:
        sweep(run, args.out, args.final_only, args.games, exploration=exploration)