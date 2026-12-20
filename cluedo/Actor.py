# Cluedo Actor Superclass
from GameEngine import ActionTypes, AFTER_SUGGEST
import random

UNKNOWN, YES, NO = 0, 1, 2

class CluedoActor():

    def __init__(self, strategy, knowledge_class=None):
        self.strategy = strategy
        self.knowledge_class = knowledge_class or Knowledge

    def __repr__(self):
        return f"CluedoActor({self.strategy.main.__name__}, {self.strategy.after_suggest.__name__}, {self.knowledge_class.__name__})"

    def reset(self, gameEngine, seat, n, hand, public_cards, seed):
        self.gameEngine = gameEngine
        self.seat = seat
        self.n = n
        self.hand = hand
        self.public_cards = public_cards
        self.last_action = None
        self.knowledge = self.knowledge_class(seat, n, hand, public_cards)
        self.seed = seed
        self.rng = random.Random(f"{seed}-{seat}")
    
    def observe(self, event):
        #print("Observing game state:", game_state)
        self.knowledge.observe(event)
    
    def act(self, game_state):
        action = self.strategy.getStrategy(game_state, self.knowledge, self.rng)
        #print("Acting with action:", action)
        self.last_action = action
        return action

    # Basic reveal strategy: reveal the first matching card in hand
    def choose_reveal(self, suggestion, suggesting_player):
        for card in suggestion:
            if card in self.hand:
                return card

    def get_knowledge(self):
        return self.knowledge.table

    def get_candidates(self):
        return self.knowledge.candidates()

    def get_accusation_candidates(self):
        return self.knowledge.accusation_candidates()

    def get_suggestion_counts(self):
        return self.knowledge.suggested

# Knowledge representation for Cluedo game, tracking known and possible card ownerships
class Knowledge:
    def __init__(self, seat, n, hand, face_up):
        self.seat = seat
        self.n = n
        self.hand_size = 18 // n
        self.table = [[UNKNOWN] * 21 for _ in range(n)]
        self.suggested = [[0] * 21 for _ in range(n)]
        self.one_of = []                # (answerer, set of cards) rules
        self.wrong_accusations = set()
        self.face_up = set(face_up)
        self.hand = hand

        # Rule 1: face-up cards are NO for everyone; my row is fully known
        for card in face_up:
            for s in range(n):
                self.table[s][card] = NO
        for card in range(21):
            self.table[seat][card] = YES if card in hand else NO
        
        self.propagate()

    def apply_owner_and_full_hands(self):
      changed = False
      # Rule 5: one owner per card
      for card in range(21):
          owners = [s for s in range(self.n) if self.table[s][card] == YES]
          if owners:
              for s in range(self.n):
                  if s != owners[0] and self.table[s][card] == UNKNOWN:
                      self.table[s][card] = NO
                      changed = True
      # Rule 6: a full hand means the rest of that row is NO
      for s in range(self.n):
          if self.table[s].count(YES) == self.hand_size:
              for card in range(21):
                  if self.table[s][card] == UNKNOWN:
                      self.table[s][card] = NO
                      changed = True
      return changed

    def observe(self, event):
        if event["kind"] == ActionTypes.SUGGEST:
            # Rule 2: everyone who passed has none of the three cards
            for s in event["passed"]:
                for card in event["cards"]:
                    self.table[s][card] = NO
            # Rule 3: a card shown to me
            if event["shown"] is not None:
                self.table[event["answerer"]][event["shown"]] = YES
            # Rule 4: someone else answered, so they hold at least one of the three
            elif event["answerer"] is not None:
                self.one_of.append((event["answerer"], set(event["cards"])))
            # Update the suggested table
            for card in event["cards"]:
                self.suggested[event["seat"]][card] += 1
        elif event["kind"] == ActionTypes.ACCUSE and not event["correct"]:
            self.wrong_accusations.add(tuple(event["cards"]))
        self.propagate()

    # Apply the "one-of" rule: if a player must have one of a set of cards, deduce ownership when possible
    def apply_one_of(self):
      changed = False
      remaining = []
      for answerer, cards in self.one_of:
          if any(self.table[answerer][c] == YES for c in cards):
              continue    # already explained, nothing more to note
          cards = {c for c in cards if self.table[answerer][c] != NO}
          if len(cards) == 1:
              self.table[answerer][cards.pop()] = YES
              changed = True
          else:
              remaining.append((answerer, cards))
      self.one_of = remaining
      return changed

    def propagate(self):
        while self.apply_one_of() | self.apply_owner_and_full_hands(): 
            pass

    # Determine the set of candidate cards for each category (suspects, weapons, rooms) based on current knowledge.
    def candidates(self):
        result = []
        for lo, hi in ((0, 6), (6, 12), (12, 21)):
            cards = [c for c in range(lo, hi)
                    if c not in self.face_up
                    and all(self.table[s][c] != YES for s in range(self.n))]
            # Any card that is known to be held by no player is in the envelope and therefore no other cards from that category are candidates.
            known = [c for c in cards if all(self.table[s][c] == NO for s in range(self.n))]
            result += known[:1] or cards # weird syntax, but known has to be a list to append to result
        return result

    # Generate all possible accusation combinations based on current knowledge and eliminated wrong accusations
    def accusation_candidates(self):
        c = self.candidates()
        return [(s, w, r)
                for s in c if s < 6
                for w in c if 6 <= w < 12
                for r in c if r >= 12
                if (s, w, r) not in self.wrong_accusations]


    # Add whitespace to properly lineup everything in the table for better readability
    def print_table(self):
        print("Current knowledge table:")
        max_seat_width = len(f"Seat {len(self.table)-1}: ")
        print(" " * max_seat_width + "".join(f"{i:2} " for i in range(len(self.table[0]))))
        for s, row in enumerate(self.table):
            print(f"Seat {s}: " + "".join(f"{'N' if x == NO else 'Y' if x == YES else '-':2} " for x in row))

    def get_table_string(self, player_hand=None):
        result = []
        
        # Header row - align with "Envelope: " (10 chars)
        result.append(" " * 10 + "".join(f"{i:2} " for i in range(len(self.table[0]))))
        
        # Add envelope row based on player's knowledge
        if player_hand is not None:
            envelope_values = []
            for card_idx in range(len(self.table[0])):
                if card_idx in player_hand:
                    # Player is holding this card, so it's not in envelope
                    envelope_values.append('N')
                else:
                    # Check if player knows anyone is holding this card
                    card_known_in_hand = False
                    for seat_row in self.table:
                        if seat_row[card_idx] == YES:
                            card_known_in_hand = True
                            break
                    envelope_values.append('N' if card_known_in_hand else '-')
            
            envelope_row = "Envelope: " + "".join(f"{v:2} " for v in envelope_values)
            result.append(envelope_row)
        
        # Seat rows - pad to same width as "Envelope: "
        for s, row in enumerate(self.table):
            seat_values = ['N' if x == NO else 'Y' if x == YES else '-' for x in row]
            seat_label = f"Seat {s}: ".ljust(10)
            result.append(seat_label + "".join(f"{v:2} " for v in seat_values))
        return "\n".join(result)

class GullibleKnowledge(Knowledge):
    # update player to NO on cards that they suggest unless they are already explicitly known to have them
    def observe(self, event):
        if event["kind"] == ActionTypes.SUGGEST:
            for card in event["cards"]:
                if self.table[event["seat"]][card] != YES:
                    self.table[event["seat"]][card] = NO
        super().observe(event)

    # False beliefs can mark every card in a category as held. Since the envelope
    # always holds one, fall back to every card in that category we can't see.
    def candidates(self):
        result = super().candidates()
        for lo, hi in ((0, 6), (6, 12), (12, 21)):
            if not any(lo <= c < hi for c in result):
                result += [c for c in range(lo, hi) if c not in self.face_up and c not in self.hand]
        return result

class NoInferenceKnowledge(Knowledge):
    # This class does not perform any inference beyond direct observations.
    def propagate(self):
        while self.apply_owner_and_full_hands():
            pass