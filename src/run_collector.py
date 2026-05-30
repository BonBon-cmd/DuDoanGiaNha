import argparse
import json
import logging
import time
from pathlib import Path

from src.chotot_collector import build_logger, collect_once


def load_interval(config_path: str) -> int:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return int(cfg.get("poll_interval_seconds", 100))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chotot collector continuously")
    parser.add_argument("--config", default="config/settings.json", help="Path to config JSON")
    parser.add_argument("--interval", type=int, default=None, help="Override polling interval in seconds")
    parser.add_argument("--max-cycles", type=int, default=0, help="Stop after N cycles; 0 means infinite")
    args = parser.parse_args()

    Path("logs").mkdir(parents=True, exist_ok=True)
    build_logger()

    interval = args.interval if args.interval is not None else load_interval(args.config)
    cycle = 0

    while True:
        cycle += 1
        try:
            result = collect_once(args.config)
            logging.info(
                "Cycle %s finished | seen=%s | city_matched=%s | new_saved=%s",
                cycle,
                result["seen"],
                result["city_matched"],
                result["new_saved"],
            )
        except Exception:
            logging.exception("Cycle %s failed", cycle)

        if args.max_cycles > 0 and cycle >= args.max_cycles:
            logging.info("Reached max cycles (%s), stopping", args.max_cycles)
            break

        logging.info("Sleeping for %s seconds", interval)
        time.sleep(interval)


if __name__ == "__main__":
    main()
