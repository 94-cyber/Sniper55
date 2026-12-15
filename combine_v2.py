"""Combine v2 confidence adjustment (Hoa, Dec 14 1:27 AM).
Input: signed confidence from his predictor (-100..+100, sign = direction).
Buckets from his Dec 13 11:55 PM-1:15 AM sample (44 calls, in-sample):
  |conf| <10   follow   2/2
  10-24        follow   4/5   (15m: 3/4)
  25-49        follow  10/15
  50-69        FLIP     follow was 5/13 (38%) -> flip 8/13
  70-82        follow   5/6   (15m: 3/3)
  >82          FLIP     follow was 0/3 -> flip 3/3 (15m +85 failed)
In-sample v2: 32/44 (72.7%) vs 26/44 (59.1%) raw. Small sample, tuned
on the same calls - shadow-log before trusting. Excluding the first
4 late calls (38-49s before close): raw 22/40, v2 28/40 (70%).
"""
def combine_v2(conf, tf="5m"):
    """Return (direction, action, bucket). Only 55%+ ranges visible (Hoa Dec 14 11:30 PM)."""
    a = abs(conf)
    base = "UP" if conf >= 0 else "DOWN"
    opp = "DOWN" if base == "UP" else "UP"
    if 6 <= a <= 8: return base, "follow", "6-8"
    if a == 43: return base, "follow", "43"
    if 53 <= a <= 60: return base, "follow", "53-60"
    if 68 <= a <= 72: return base, "follow", "68-72"
    if 83 <= a <= 85: return base, "follow", "83-85"
    if a >= 93: return opp, "flip", "93+ flip"
    return base, "follow", "hidden"

if __name__ == "__main__":
    for c in [5, 13, 23, 31, 51, 66, 73, 81, 85, 90, 93, -2, -58]:
        print(c, combine_v2(c))
