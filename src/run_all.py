"""
Runner thống nhất: thu thập từ cả 3 nguồn (Chotot, Alonhadat, Mogi) mỗi N giây.
Mặc định: 60 giây/vòng.

Log riêng: logs/run_all.log  (tóm tắt mỗi cycle + tổng tích lũy)

Chạy:
    python -m src.run_all
    python -m src.run_all --interval 60
    python -m src.run_all --interval 60 --max-cycles 100
"""
import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

from src.chotot_collector import collect_once as chotot_collect
from src.scraper_alonhadat import collect as alonhadat_collect
from src.scraper_mogi import collect as mogi_collect

# Logger riêng dành cho run_all (không dùng root logger)
log = logging.getLogger("run_all")


def setup_logger() -> None:
    """Cấu hình logger ghi vào logs/run_all.log và console."""
    Path("logs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")

    # File handler — ghi vào run_all.log
    fh = logging.FileHandler("logs/run_all.log", encoding="utf-8")
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(ch)

    # Tắt propagate để không lẫn vào root logger / collector.log
    log.propagate = False

    # Cũng cấu hình root logger tối giản (cho scraper_alonhadat/mogi gọi logging.info)
    root_fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | [detail] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    root_fh = logging.FileHandler("logs/run_all.log", encoding="utf-8")
    root_fh.setFormatter(root_fmt)
    root_fh.setLevel(logging.WARNING)  # Chỉ ghi WARNING trở lên từ sub-scrapers

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler()],
    )


def load_interval(config_path: str) -> int:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return int(cfg.get("poll_interval_seconds", 60))


def _row(source: str, seen: int, new: int, total: int, ok: bool) -> str:
    status = "OK " if ok else "ERR"
    return (f"  [{status}] {source:<12} "
            f"seen={seen:>5}  new={new:>4}  total_acc={total:>6}")


def run_cycle(config_path: str, totals: Dict[str, int]) -> Dict[str, dict]:
    results = {}

    # ── 1. Chotot ──────────────────────────────────────────────
    try:
        r = chotot_collect(config_path)
        totals["chotot"] += r["new_saved"]
        results["chotot"] = {"seen": r["seen"], "new": r["new_saved"],
                              "total": totals["chotot"], "ok": True}
    except Exception as exc:
        log.warning("[chotot] FAILED: %s", exc)
        results["chotot"] = {"seen": 0, "new": 0, "total": totals["chotot"], "ok": False}

    # ── 2. Alonhadat ───────────────────────────────────────────
    try:
        r = alonhadat_collect(
            max_pages=20,
            jsonl_out="data/raw/alonhadat_ads.jsonl",
            delay=1.0,
        )
        totals["alonhadat"] += r["new_saved"]
        results["alonhadat"] = {"seen": r["seen"], "new": r["new_saved"],
                                 "total": totals["alonhadat"], "ok": True}
    except Exception as exc:
        log.warning("[alonhadat] FAILED: %s", exc)
        results["alonhadat"] = {"seen": 0, "new": 0, "total": totals["alonhadat"], "ok": False}

    # ── 3. Mogi ────────────────────────────────────────────────
    try:
        r = mogi_collect(
            max_pages_per_city=5,
            jsonl_out="data/raw/mogi_ads.jsonl",
            delay=1.0,
        )
        totals["mogi"] += r["new_saved"]
        results["mogi"] = {"seen": r["seen"], "new": r["new_saved"],
                            "total": totals["mogi"], "ok": True}
    except Exception as exc:
        log.warning("[mogi] FAILED: %s", exc)
        results["mogi"] = {"seen": 0, "new": 0, "total": totals["mogi"], "ok": False}

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 3 scrapers continuously")
    parser.add_argument("--config", default="config/settings.json")
    parser.add_argument("--interval", type=int, default=None,
                        help="Chu kỳ thu thập (giây), mặc định 60")
    parser.add_argument("--max-cycles", type=int, default=0,
                        help="Số vòng tối đa (0 = vô hạn)")
    args = parser.parse_args()

    setup_logger()

    interval = args.interval if args.interval is not None else load_interval(args.config)
    max_cycles = args.max_cycles

    totals: Dict[str, int] = {"chotot": 0, "alonhadat": 0, "mogi": 0}

    log.info("=" * 60)
    log.info("  ALL-SOURCE COLLECTOR STARTED")
    log.info("  Interval : %s giây/vòng", interval)
    log.info("  Max cycles: %s (0=vô hạn)", max_cycles if max_cycles else "vô hạn")
    log.info("  Log file  : logs/run_all.log")
    log.info("=" * 60)

    cycle = 0
    try:
        while True:
            cycle += 1
            t0 = time.time()
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            log.info("┌─ Cycle %s | Bắt đầu lúc %s", cycle, ts)

            results = run_cycle(args.config, totals)

            elapsed = time.time() - t0
            total_new_this_cycle = sum(v["new"] for v in results.values())
            total_seen_this_cycle = sum(v["seen"] for v in results.values())

            # Bảng tổng kết vòng
            log.info("├─ Kết quả vòng %s (%.1fs):", cycle, elapsed)
            for src, d in results.items():
                log.info(_row(src, d["seen"], d["new"], d["total"], d["ok"]))
            log.info("├─ Tổng vòng này : seen=%-5s  new=%-4s", total_seen_this_cycle, total_new_this_cycle)
            grand_total = sum(totals.values())
            log.info("├─ Tổng tích lũy : chotot=%-5s  alonhadat=%-4s  mogi=%-4s  ALL=%s",
                     totals["chotot"], totals["alonhadat"], totals["mogi"], grand_total)

            if max_cycles > 0 and cycle >= max_cycles:
                log.info("└─ Đã đủ %s vòng, dừng lại.", max_cycles)
                break

            wait = max(0.0, interval - elapsed)
            log.info("└─ Ngủ %.1fs → vòng tiếp theo lúc %s",
                     wait,
                     datetime.fromtimestamp(time.time() + wait).strftime("%H:%M:%S"))
            time.sleep(wait)
    except KeyboardInterrupt:
        log.info("Nhận tín hiệu dừng (Ctrl+C).")

    log.info("=" * 60)
    log.info("  KẾT THÚC | Tổng đã lưu: %s tin", sum(totals.values()))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
