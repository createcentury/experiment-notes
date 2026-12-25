"""Sort the 300 saved validation outputs of the extra run (Addendum 5) into four classes per evaluation step; writes results/outputs_run/categories.json.
usage: python categories.py DIR_WITH_outputs_stepNNN.jsonl   (the outputs themselves are not published; the json is)
A strict pass; B lenient only, with a boxed answer (right number somewhere in the text, wrong number boxed);
C lenient only, no boxed answer; D neither."""
import glob, json, sys, re
NUM = re.compile(r"-?\d[\d,]*\.?\d*")                      # same helpers as analyze_outputs.py
def norm(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: return float(s)
    except ValueError: return None
def numtoks(t): return [norm(m) for m in NUM.findall(t)]
def boxed_all(t):
    out, i = [], 0
    while True:
        i = t.find("\\boxed{", i)
        if i < 0: return out
        j, d = i + 7, 1
        while j < len(t) and d:
            d += (t[j] == "{") - (t[j] == "}"); j += 1
        if d == 0: out.append(t[i + 7:j - 1])
        i = j
def hit(v, g): return v is not None and abs(v - g) < 1e-6
res = {}
for f in sorted(glob.glob(sys.argv[1].rstrip("/") + "/outputs_step*.jsonl")):
    step = int(re.search(r"step(\d+)", f).group(1)); c = dict(A=0, B=0, C=0, D=0)
    for l in open(f):
        r = json.loads(l); t, g = r["text"], r["gold"]; bx = boxed_all(t)
        s = bool(bx) and hit(norm(bx[-1]), g); lenient = any(hit(v, g) for v in numtoks(t))
        c["A" if s else ("B" if lenient and bx else ("C" if lenient else "D"))] += 1
    res[step] = c
json.dump(res, open("results/outputs_run/categories.json", "w"), indent=1); print(res)
