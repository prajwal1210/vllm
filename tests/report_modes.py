"""3-way comparison of baseline / rollback-EC / append-EC captures.

Answers, directly:
  1. Do the two injection modes produce different outputs?  (rollback-EC vs append-EC)
  2. Is append shorter?                                       (char/token length stats)
  3. Does either mode reproduce the baseline?                (EC vs baseline)
Plus a determinism sanity check: the baseline (cache empty) should be identical
across the two runs, since injection_mode only matters on a cache hit.

Usage:
  python tests/report_modes.py --rollback rb.json --append ap.json
"""
import argparse
import json
import statistics


def load(path):
    with open(path) as f:
        return json.load(f)["records"]


def _eq(a, b):
    return (a or "") == (b or "")


def _stat(xs):
    return (f"mean={statistics.mean(xs):6.0f}  median={statistics.median(xs):6.0f}  "
            f"min={min(xs):5d}  max={max(xs):5d}")


def main(args):
    rb = load(args.rollback)
    ap = load(args.append)
    prompts = list(rb.keys())
    n = len(prompts)

    print("=" * 104)
    print("Per-prompt character counts   (BL=baseline  RB=rollback-EC  AP=append-EC)")
    print(f"{'prompt':47s} {'BL':>6s} {'RB':>6s} {'AP':>6s}   {'RB=AP':>5s} {'RB=BL':>5s} {'AP=BL':>5s}")
    print("-" * 104)

    bl_c, rb_c, ap_c = [], [], []
    bl_t, rb_t, ap_t = [], [], []
    n_rb_eq_ap = n_rb_eq_bl = n_ap_eq_bl = n_bl_consistent = 0

    for pr in prompts:
        b = rb[pr]["baseline"]
        r = rb[pr]["ec"]
        a = ap[pr]["ec"]
        ap_bl = ap[pr]["baseline"]

        bl_consistent = _eq(b["content"], ap_bl["content"])
        rb_eq_ap = _eq(r["content"], a["content"])
        rb_eq_bl = _eq(r["content"], b["content"])
        ap_eq_bl = _eq(a["content"], b["content"])

        n_bl_consistent += bl_consistent
        n_rb_eq_ap += rb_eq_ap
        n_rb_eq_bl += rb_eq_bl
        n_ap_eq_bl += ap_eq_bl

        bl_c.append(b["chars"]); rb_c.append(r["chars"]); ap_c.append(a["chars"])
        for store, rec in ((bl_t, b), (rb_t, r), (ap_t, a)):
            if rec.get("completion_tokens") is not None:
                store.append(rec["completion_tokens"])

        mark = lambda x: "Y" if x else "."
        print(f"{pr[:47]:47s} {b['chars']:6d} {r['chars']:6d} {a['chars']:6d}   "
              f"{mark(rb_eq_ap):>5s} {mark(rb_eq_bl):>5s} {mark(ap_eq_bl):>5s}")

    print("-" * 104)
    print("Content length (characters)")
    print(f"  baseline    : {_stat(bl_c)}")
    print(f"  rollback-EC : {_stat(rb_c)}")
    print(f"  append-EC   : {_stat(ap_c)}")
    if bl_t and rb_t and ap_t:
        print("Completion tokens (from API usage)")
        print(f"  baseline    : {_stat(bl_t)}")
        print(f"  rollback-EC : {_stat(rb_t)}")
        print(f"  append-EC   : {_stat(ap_t)}")
    print()
    print("Exact-string agreement")
    print(f"  baseline consistent across runs : {n_bl_consistent}/{n}  "
          f"(should be {n}/{n} if deterministic)")
    print(f"  rollback-EC == append-EC        : {n_rb_eq_ap}/{n}  "
          f"(low => the modes really differ)")
    print(f"  rollback-EC == baseline         : {n_rb_eq_bl}/{n}")
    print(f"  append-EC   == baseline         : {n_ap_eq_bl}/{n}")
    print("=" * 104)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollback", required=True)
    p.add_argument("--append", required=True)
    main(p.parse_args())
