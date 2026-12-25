"""The whole chain on a made record in which the answer is known: five types share the signs of their failures, one type has a sign of its own (transfer errors). Usage: test_choose.py SCRATCH_FOLDER"""
import json, os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.dirname(here)]
from make_record import make
def test(work):
    import numpy as np
    from newtype.settings import N, O
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/run"); files, _ = make(work + "/rec", 5, scale=1.6)
    env = dict(os.environ, NT_BASE=work + "/rec/", NT_FILES=" ".join(files), NT_WORKERS="2", NT_LEAST="100", NT_DRAWS="1", NT_TESTED="15", PYTHONPATH=os.path.dirname(here) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for m in ("windows", "choose"): subprocess.run([sys.executable, "-B", "-m", "newtype." + m, "fort"], cwd=work + "/run", env=env, check=True, stdout=subprocess.DEVNULL)
    z = np.load(work + "/run/out/choice.npz"); T = [r["type"] for r in json.load(open(work + "/run/out/choice.json"))]; odd = T.index("MG08ACA16TA"); r, one = z["o_row"], z["n_found"][:, :, 0]; learned = [i for i, s in enumerate(N) if s[0] != "equal weights"]; same = [i for i in range(len(T)) if i != odd]; own = lambda t, k: z["o_found"][(r[:, 0] == t) & (r[:, 1] == k), :, 0].mean(0)
    a = one[odd][learned].max() < .1 and own(odd, 20).min() > .6 and one[odd][0] > .6; b = all(abs(own(t, 5)[:11].max() - one[t][0]) < .08 and one[t].min() > .6 for t in same); past = z["n_past"][:, 0, :, 0, 0]; c = np.nanmax(past) < .05 and np.nanmean(past) < .02
    print("type with its own sign: borrowed at most", one[odd][learned].max().round(2), "own with 20 failures at least", own(odd, 20).min().round(2), "| the others: equal weights", one[same][:, 0].round(2).tolist(), "| false calls with own limits from the past", np.nanmean(past).round(4)); shutil.rmtree(work, ignore_errors=True); return bool(a and b and c)
if __name__ == "__main__": ok = test(sys.argv[1]); print("PASS" if ok else "FAIL", "test_choose"); sys.exit(not ok)
