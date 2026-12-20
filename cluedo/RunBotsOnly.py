from collections import Counter
from random import choice, randint, shuffle
from Actor import CluedoActor, Knowledge, GullibleKnowledge, NoInferenceKnowledge
from Strategies import Strategy, main_first, after_suggest_certain, main_random, main_gamble, main_bluff, after_suggest_gamble
from GameEngine import CluedoGameEngine

main_strategies = [main_first, main_random, main_gamble, main_bluff]
after_suggest_strategies = [after_suggest_certain, after_suggest_gamble]
knowledges = [Knowledge, GullibleKnowledge, NoInferenceKnowledge]

min_bots = 6
max_bots = 6
games = 100000


def combo_key(bot):
    return (bot.strategy.main.__name__, bot.strategy.after_suggest.__name__, bot.knowledge_class.__name__)


def run(nbots):
    wins = [0] * nbots
    combo_appearances = Counter()
    combo_wins = Counter()
    combo_eliminations = Counter()
    categories = [
        ("Main strategy", main_strategies, lambda bot: bot.strategy.main),
        ("After-suggest strategy", after_suggest_strategies, lambda bot: bot.strategy.after_suggest),
        ("Knowledge type", knowledges, lambda bot: bot.knowledge_class),
    ]
    appearances = [Counter() for _ in categories]
    category_wins = [Counter() for _ in categories]
    eliminations = [Counter() for _ in categories]

    print(f"\n{'=' * 20} {nbots} bots, {games} games {'=' * 20}")
    for _ in range(games):
        bots = [
            CluedoActor(
                Strategy(choice(main_strategies), choice(after_suggest_strategies)),
                choice(knowledges),
            )
            for _ in range(nbots)
        ]
        slot = {id(bot): idx for idx, bot in enumerate(bots)}
        for bot in bots:
            combo_appearances[combo_key(bot)] += 1
            for (_, _, get_category), counts in zip(categories, appearances):
                counts[get_category(bot)] += 1
        shuffle(bots)
        game = CluedoGameEngine(randint(0, 1000000))
        game.start(bots)
        game.play()
        for bot in game.eliminated_players:
            combo_eliminations[combo_key(bot)] += 1
            for (_, _, get_category), counts in zip(categories, eliminations):
                counts[get_category(bot)] += 1
        if game.winner is not None:
            wins[slot[id(game.winner)]] += 1
            combo_wins[combo_key(game.winner)] += 1
            for (_, _, get_category), counts in zip(categories, category_wins):
                counts[get_category(game.winner)] += 1

    print(f"bot slots 1-{nbots - 1} avg winrate:", sum(wins) / (games * (nbots)))
    print("no winner:", (games - sum(wins)) / games)
    print("fair share would be:", 1 / nbots)
    for (label, options, _), entered, won, eliminated in zip(
        categories, appearances, category_wins, eliminations
    ):
        print(f"\n{label} (wins / eliminations / appearances):")
        for option in options:
            print(f"  {option.__name__}: {won[option]} / {eliminated[option]} / {entered[option]}")

    print("\nCombination (main / after-suggest / knowledge): winrate (wins / eliminations / appearances):")
    for key in sorted(combo_appearances, key=lambda k: combo_wins[k] / combo_appearances[k], reverse=True):
        n = combo_appearances[key]
        print(f"  {' / '.join(key)}: {combo_wins[key] / n:.3f} ({combo_wins[key]} / {combo_eliminations[key]} / {n})")

def main():
    for nbots in range(min_bots, max_bots + 1):
        run(nbots)

if __name__ == "__main__":
    main()
