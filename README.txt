CLUEDORL
Reinforcement learning agents (PPO) that play Cluedo against rule-based bots
or copies of themselves.


SETUP
    python -m venv .venv
    source .venv/bin/activate
    pip install -r cluedo/requirements.txt
    cd cluedo
Run all commands below from inside cluedo/.


TRAIN
    python RL.py train --method bots --seed 0 --max_frames 16384000

Each run is saved in checkpoints/<method>_run_<timestamp>_<seed>/


EVALUATE
    python RL.py eval

Plays 2000 games against the test bots at each player count (3 to 6) and prints
the win rates. The combined score is the average of win rate x player count,
so 1.0 is a fair share. Score is only used as an internal metric for training and isn't reported.

To evaluate another model, change the default path in load_actor in RL.py.


PLOT A TRAINING RUN
    python RL.py plots

Saves train_plot.png and eval_plot.png in the run's folder. To plot another run,
change the path at the bottom of RL.py.


EXPERIMENTS AND ANALYSIS
    python -m evaluation.Experiment    plays the models listed in evaluation/models.txt,
                                       writes to evaluation/analysis/
    python -m evaluation.Analysis      makes plots from evaluation/analysis/

The experiments need checkpoints/<model>/final.pt for every model in
evaluation/models.txt.
