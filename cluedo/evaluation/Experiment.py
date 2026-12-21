from pathlib import Path

import bots
from evaluation.Analysis import analyse_bot, analyse_model, analyse_model_vs_model, play_video_game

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
        path = Path(__file__).parent.parent / "checkpoints" / model / "final.pt"
        analyse_model(path, model, bot_lists, Path(__file__).parent / "analysis" / model, games=numgames, seed=seed+i)
        for botname, bot in bots.botMap.items():
            if bot in bots.BASELINE:
                analyse_bot(path, model, bot, botname, Path(__file__).parent / "analysis" / model, games=numgames, seed=seed+i+1)

    run_head_to_head(models, seed, numgames)

def run_head_to_head(models, seed, numgames):
    root = Path(__file__).parent
    half = len(models) // 2
    for model1, model2 in zip(models[:half], models[half:]):
        path1 = root.parent / "checkpoints" / model1 / "final.pt"
        path2 = root.parent / "checkpoints" / model2 / "final.pt"
        out_dir = root / "analysis" / f"{model1}_vs_{model2}"
        analyse_model_vs_model(path1, model1, path2, model2, out_dir, games=numgames, seed=seed)

def run_video_game(seed=0):
    selfplayModel = Path(__file__).parent.parent / "checkpoints" / "self_run_20261128-101256_1" / "final.pt"
    bottrainedModel = Path(__file__).parent.parent / "checkpoints" / "bots_run_20261128-101236_1" / "final.pt"
    bot = bots.botMap["random_gamble_knowledge_bot"]
    play_video_game(selfplayModel, bottrainedModel, bot, games=1, seed=seed)

if __name__ == "__main__":
    seed = 42
    numgames = 1000
    #run_video_game(seed=seed)
    run_all_experiments(seed=seed, numgames=numgames)