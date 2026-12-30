"""Run the campaign capacity examples against the study."""
import json
import sys

from study import contact_count


def observe(n, percent):
    try:
        return contact_count(n, percent)
    except ValueError:
        return "invalid"


if __name__ == "__main__":
    print(json.dumps({k: observe(*v) for k, v in json.load(sys.stdin).items()}))
