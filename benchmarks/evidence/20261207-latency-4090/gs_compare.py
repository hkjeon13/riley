import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
for name in a:
    ca, cb = a[name]["counts"], b[name]["counts"]
    keys = set(ca) | set(cb)
    na, nb = sum(ca.values()), sum(cb.values())
    tvd = 0.5 * sum(abs(ca.get(k, 0) / na - cb.get(k, 0) / nb) for k in keys)
    top = sorted(keys, key=lambda k: -(ca.get(k, 0) + cb.get(k, 0)))[:6]
    print(f"{name}: TVD={tvd:.3f} distinct a={len(ca)} b={len(cb)}  top: " + ", ".join(f"{k}:{ca.get(k,0)}/{cb.get(k,0)}" for k in top))
    print("   a:", a[name]["samples"][:3]); print("   b:", b[name]["samples"][:3])
