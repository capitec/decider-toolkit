"""Run many random pipelines, print how many cells are wrong, and a script for each new kind of failure."""
import argparse
import sys
from collections import Counter, defaultdict

from tests.fuzz.generate import case
from tests.fuzz.harness import ENGINES, failures, kind, report
from tests.fuzz.known import known


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.fuzz", description=__doc__)
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--count", type=int, default=1000, help="how many seeds")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    args = parser.parse_args()
    tally, open_bugs, new, seeds = Counter(), Counter(), {}, defaultdict(set)
    for seed in range(args.start, args.start + args.count):
        c = case(seed)
        found = failures(c, args.engines, tally)
        tally["failing"] += bool(found)
        open_bugs.update({name for way in found for name in known(c.tree, way)})
        for way, wrong in found.items():
            if not known(c.tree, way):
                seeds[kind(wrong)].add(seed)
                new.setdefault(kind(wrong), (seed, c, way, wrong))

    print(f"wrong cells per 10,000 cases: {tally['wrong'] * 10_000 // args.count}, "
          f"failing cases per 10,000: {tally['failing'] * 10_000 // args.count}")
    print(f"{args.count} cases from seed {args.start} on {', '.join(args.engines)}; polars refused {tally['refused']}")
    for name, count in open_bugs.most_common():
        print(f"failing with an open bug, {name}: {count}")
    for what, first in new.items():
        print(f"\nNEW, {len(seeds[what])} cases, seeds {sorted(seeds[what])[:5]}: {what}\n\n{report(*first)}")
    return bool(new)


if __name__ == "__main__":
    sys.exit(main())
