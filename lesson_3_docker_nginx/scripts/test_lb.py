"""Gửi N request qua Nginx và đếm container nào phục vụ -> kiểm tra phân phối tải.

    python scripts/test_lb.py --url http://localhost:8080 --n 30
"""
import argparse
import collections
import json
import sys
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252

    counter, order, lat = collections.Counter(), [], []
    for _ in range(args.n):
        t0 = time.perf_counter()
        with urllib.request.urlopen(f"{args.url}/whoami", timeout=5) as r:
            inst = json.load(r)["instance"]
        lat.append((time.perf_counter() - t0) * 1000)
        counter[inst] += 1
        order.append(inst)
    print("Thứ tự phục vụ:", " ".join(order[:12]), "..." if args.n > 12 else "")
    print("| Instance | Requests | % |\n|---|---|---|")
    for inst, c in sorted(counter.items()):
        print(f"| {inst} | {c} | {100 * c / args.n:.1f} |")
    print(f"Latency: trung bình {sum(lat) / len(lat):.1f} ms, max {max(lat):.1f} ms")
    assert len(counter) > 1, "chỉ 1 instance phục vụ -> load balancing chưa hoạt động"


if __name__ == "__main__":
    main()
