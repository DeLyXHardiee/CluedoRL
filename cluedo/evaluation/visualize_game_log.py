import sys
from pathlib import Path


GREEN = "\033[92m"
RED = "\033[91m"
BRIGHT_YELLOW_BG = "\033[30;103m"
RESET = "\033[0m"


def parse_game_log(filename="game_log.txt"):
    path = Path(filename)
    if not path.exists():
        print("File not found: {}".format(path))
        return None

    events = []
    current_event = None
    knowledge_tables = {}
    candidate_sets = {}
    current_player = None
    table_lines = []
    in_table = False

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.rstrip()

        if line.startswith("Broadcasting event:"):
            if current_event is not None:
                current_event["knowledge_tables"] = knowledge_tables
                current_event["candidate_sets"] = candidate_sets
                events.append(current_event)

            if " | " in line:
                event_text, envelope = line.rsplit(" | ", 1)
            else:
                event_text, envelope = line, None

            current_event = {"event": event_text, "envelope": envelope}
            knowledge_tables = {}
            candidate_sets = {}
            current_player = None
            table_lines = []
            in_table = False

        elif line.startswith("--- ") and " view after turn ---" in line:
            title = line[4:-len(" view after turn ---")].strip()
            if "[Seat" in title:
                name, seat = title.split("[Seat", 1)
                current_player = "{}[Seat{}".format(name.strip() + " ", seat).rstrip()
            else:
                current_player = title

            knowledge_tables[current_player] = []
            candidate_sets[current_player] = None
            table_lines = []
            in_table = True

        elif current_player is not None and line.startswith("Candidates: "):
            candidate_sets[current_player] = line[len("Candidates: "):]

        elif in_table:
            if not line.strip():
                if table_lines:
                    knowledge_tables[current_player] = table_lines
                    table_lines = []
                    in_table = False
            elif not line.startswith("Envelope:"):
                table_lines.append(line)

    if current_event is not None:
        current_event["knowledge_tables"] = knowledge_tables
        current_event["candidate_sets"] = candidate_sets
        events.append(current_event)

    return events


def colorize_table(lines, previous_lines=None):
    if previous_lines is None:
        return lines

    result = []
    for i, line in enumerate(lines):
        if i >= len(previous_lines):
            result.append(line)
            continue
        previous = previous_lines[i]

        if ":" not in line or line.startswith(" "):
            result.append(line)
            continue

        colon = line.index(":")
        label = line[:colon + 1]
        rest = line[colon + 1:]

        if colon >= len(previous) or previous[colon] != ":":
            result.append(line)
            continue

        previous_rest = previous[colon + 1:]
        colored_rest = ""
        pos = 0

        while pos < len(rest):
            if pos + 1 < len(rest):
                value = rest[pos:pos + 2]
                old_value = previous_rest[pos:pos + 2] if pos + 2 <= len(previous_rest) else "  "
                following = rest[pos + 2] if pos + 2 < len(rest) else ""

                if value.strip() != old_value.strip():
                    if "Y" in value:
                        colored_rest += GREEN + value + RESET + following
                    elif "N" in value:
                        colored_rest += RED + value + RESET + following
                    else:
                        colored_rest += value + following
                else:
                    colored_rest += value + following
                pos += 3
            else:
                colored_rest += rest[pos]
                pos += 1

        result.append(label + colored_rest)

    return result


def display_event(event_num, event, previous_event=None, is_last=False):
    print("\n" + "=" * 120)
    if event.get("envelope"):
        print("EVENT {} | {}".format(event_num, event["envelope"]))
    else:
        print("EVENT {}".format(event_num))
    print("=" * 120)

    event_text = event["event"]
    if is_last and "ActionTypes.ACCUSE" in event_text:
        print(BRIGHT_YELLOW_BG + event_text + RESET)
    else:
        print(event_text)

    tables = event.get("knowledge_tables", {})
    if not tables:
        return

    print("\nKNOWLEDGE STATES:")
    previous_tables = previous_event.get("knowledge_tables", {}) if previous_event else {}

    for player, lines in tables.items():
        colored = colorize_table(lines, previous_tables.get(player))
        print("\n  {}:".format(player))

        candidates = event.get("candidate_sets", {}).get(player)
        if candidates is not None:
            print("  Possible candidates: {}".format(candidates or "(none)"))
            print()

        for line in colored:
            print("  " + line)


def main():
    logfile = sys.argv[1] if len(sys.argv) > 1 else "game_log.txt"

    print("Loading game log from: {}".format(logfile))
    events = parse_game_log(logfile)

    if not events:
        return

    print("Found {} events\n".format(len(events)))
    event_num = 0

    while True:
        previous = events[event_num - 1] if event_num > 0 else None
        display_event(
            event_num + 1,
            events[event_num],
            previous,
            event_num == len(events) - 1,
        )

        print("\n" + "-" * 120)
        print("Event {}/{}".format(event_num + 1, len(events)))
        command = input("Commands: [n]ext, [p]revious, [g]oto #, [q]uit: ").strip().lower()

        if command == "q":
            break
        if command == "n":
            if event_num < len(events) - 1:
                event_num += 1
            else:
                print("Already at last event")
        elif command == "p":
            if event_num > 0:
                event_num -= 1
            else:
                print("Already at first event")
        elif command.startswith("g"):
            try:
                target = int(command.split()[1]) - 1
            except (ValueError, IndexError):
                print("Usage: g <event_number>")
            else:
                if 0 <= target < len(events):
                    event_num = target
                else:
                    print("Event number must be between 1 and {}".format(len(events)))
        else:
            print("Unknown command")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
