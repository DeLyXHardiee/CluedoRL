from pathlib import Path
import math
import random

from Actor import CluedoActor, Knowledge, GullibleKnowledge, NoInferenceKnowledge
from Strategies import Strategy, main_first, main_random, main_gamble, main_bluff, after_suggest_certain, after_suggest_gamble
from GameEngine import CluedoGameEngine
from RL import RLActor, load_actor
import bots
from functools import partial
from Analysis import analyse_bot, analyse_model, analyse_model_vs_bot, analyse_model_vs_model, play_video_game
    
main_strategies = [main_first, main_random, main_gamble, main_bluff]
after_suggest_strategies = [after_suggest_certain, after_suggest_gamble]
knowledges = [Knowledge, GullibleKnowledge, NoInferenceKnowledge]

class Experiment:
    def __init__(self, name="", players=None, seed=0, num_games=1):
        self.name = name
        self.players = players if players is not None else []
        self.player_count = len(self.players)
        self.seed = seed
        self.num_games = num_games
        self.games = []

    def run(self):
        for i in range(self.num_games):
            game = CluedoGameEngine(seed=self.seed + i)
            #if i % 1000 == 0:
            #    print(f"Starting game {i}")
            game.start(self.players)
            game.play()
            self.games.append(game.get_game_dict())
        return self.games

def evaluate(experiment):
    print(f"Experiment {experiment.name}")
    games = experiment.run()
    stats = {
        "total_games": len(games),
        "wins": {player: 0 for player in experiment.players},
        "eliminations": {player: 0 for player in experiment.players},
        "win_rates": {},
        "win_rate_95_half_widths": {},
    }
    for game in games:
        if "winner" in game and game["winner"] is not None:
            stats["wins"][game["winner"]] += 1
        for eliminated in game.get("eliminated_players", []):
            stats["eliminations"][eliminated] += 1
    for index, player in enumerate(experiment.players):
        if games:
            rate = stats["wins"][player] / len(games)
            half_width = 1.96 * math.sqrt(rate * (1 - rate) / len(games))
            stats["win_rates"][player] = rate
            stats["win_rate_95_half_widths"][player] = half_width
            print(f"Player {index} ({player}): win rate {rate:.3f} +/- {half_width:.3f} over {len(games)} games and {stats['eliminations'][player]} eliminations")
        else:
            stats["win_rates"][player] = None
            stats["win_rate_95_half_widths"][player] = None
    #print(stats)
    print()
    return stats, games

def run_experiment(name, players, seed=0, num_games=1000):
    experiment = Experiment(name=name, players=players, seed=seed, num_games=num_games)
    return evaluate(experiment)

def run_all_experiments(seed=0, numgames=1000):
    bot_lists = []
    bot_lists.append(bots.BotList(f"all_bots", bots.all_bots()))
    bot_lists.append(bots.BotList(f"test_pool", bots.TEST_POOL))
    bot_lists.append(bots.BotList(f"falls_for_bluffs", bots.FALLS_FOR_BLUFFS))
    bot_lists.append(bots.BotList(f"always_first", bots.ALWAYS_FIRST))
    bot_lists.append(bots.BotList(f"uses_bluffs", bots.USES_BLUFFS))
    bot_lists.append(bots.BotList(f"no_inference", bots.NO_INFERENCE))
    bot_lists.append(bots.BotList(f"normal_knowledge", bots.NORMAL_KNOWLEDGE))
    models = [line for line in (Path(__file__).parent/"models.txt").read_text().splitlines()]
    for i, model in enumerate(models):
        path = Path(__file__).parent / "checkpoints" / model / "final.pt"
        analyse_model(path, model, bot_lists, Path(__file__).parent / "analysis" / model, games=numgames, seed=seed+i)
    run_head_to_head(models, seed, numgames)

def run_head_to_head(models, seed, numgames):
    root = Path(__file__).parent
    half = len(models) // 2
    for model1, model2 in zip(models[:half], models[half:]):
        path1 = root / "checkpoints" / model1 / "final.pt"
        path2 = root / "checkpoints" / model2 / "final.pt"
        out_dir = root / "analysis" / f"{model1}_vs_{model2}"
        analyse_model_vs_model(path1, model1, path2, model2, out_dir, games=numgames, seed=seed)

def run_video_game(seed=0):
    selfplayModel = Path(__file__).parent / "checkpoints" / "self_run_20261128-101256_1" / "final.pt"
    bottrainedModel = Path(__file__).parent / "checkpoints" / "bots_run_20261128-101236_1" / "final.pt"
    bot = bots.botMap["random_gamble_knowledge_bot"]
    play_video_game(selfplayModel, bottrainedModel, bot, games=1, seed=seed)

if __name__ == "__main__":
    seed = 0
    numgames = 1000
    #run_video_game(seed=seed)
    run_all_experiments(seed=seed, numgames=numgames)