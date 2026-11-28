"""
Independent cross-check of the TRExFitter input histograms written by pnn-lq.py.

Recomputes every histogram from the cached arrays and the saved model (without
reusing any code from pnn-lq.py) and checks, for every mass point and sample:
  - bin contents  == k * sum(w)   over test-split events
  - bin variances == k^2 * sum(w^2) over test-split events  (proper weighted-MC errors)
  - k == full-sample yield / test-split yield, so each integral == full-sample yield
  - Background == sum of the per-sample histograms (contents and variances)
  - no under/overflow, binning matches the TRExFitter configs
plus a few global checks (duplicate events across samples, configs, campaign lumi split).

Read-only. Usage:  python validate-trex-inputs.py [hist_dir]
"""
import os
import re
import sys
import numpy as np
import uproot
import xgboost as xgb
from sklearn.model_selection import train_test_split

hist_dir   = sys.argv[1] if len(sys.argv) > 1 else "pnn_xgb/trex_inputs"
base       = "/home/champson/Dropbox/CERN/ntuples/fastframes"
sigma_ref  = 0.1        # pb, reference signal cross section
lumi       = 140000.0   # pb^-1
bin_edges  = np.linspace(0.0, 1.0, 11)
signal_dsid = {1500: 545824, 2000: 545825, 2500: 545826}   # subset used for the campaign check
cut_expr = "(taus_n_NOSYS >= 1) * (jets_n_NOSYS >= 2) * (nbJets77_NOSYS >= 1) * (abs(Mll01_NOSYS/1.0e3 - 91.2) > 10.0) * (Mll01_NOSYS/1.0e3 > 12.0) * (leps_pt_0_NOSYS/1.0e3 > 25.0) * (leps_pt_1_NOSYS/1.0e3 > 25.0) * (taus_pt_0_NOSYS/1.0e3 >= 50.0)"

n_fail = 0
def check(ok, msg):
    global n_fail
    if not ok:
        n_fail += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


# ── load cached inputs, reproduce the test split by index ─────────────────────
Xb_d = np.load("pnn_xgb/X_bkg_raw_dict.npz")
wb_d = np.load("pnn_xgb/w_bkg_raw_dict.npz")
Xs_d = np.load("pnn_xgb/X_sig_list.npz")
ws_d = np.load("pnn_xgb/w_sig_list.npz")
bkg_names = list(Xb_d.files)
masses    = sorted(int(k.split("_")[1]) for k in Xs_d.files)

Xb = np.concatenate([Xb_d[k] for k in bkg_names])
wb = np.concatenate([wb_d[k] for k in bkg_names])
lb = np.concatenate([np.full(len(Xb_d[k]), i) for i, k in enumerate(bkg_names)])
Xs = np.concatenate([Xs_d[f"mass_{m}"] for m in masses])
ws = np.concatenate([ws_d[f"mass_{m}"] for m in masses])
ms = np.concatenate([np.full(len(Xs_d[f"mass_{m}"]), m) for m in masses])

# train_test_split's permutation depends only on n_samples and random_state
_, ib_test = train_test_split(np.arange(len(Xb)), test_size=0.10, random_state=42)
_, is_test = train_test_split(np.arange(len(Xs)), test_size=0.10, random_state=42)

model = xgb.XGBClassifier()
model.load_model("pnn_xgb/pnn_model.json")
def score(X, m):
    X_m = np.concatenate([X, np.full((len(X), 1), np.log(float(m)), dtype=np.float32)], axis=1)
    return model.predict_proba(X_m)[:, 1]


# ── global checks ─────────────────────────────────────────────────────────────
print("=== Global checks ===")
check(os.path.getmtime("pnn_xgb/pnn_model.json") >= os.path.getmtime("pnn_xgb/X_bkg_raw_dict.npz"),
      "model was saved after the background cache (trained on current inputs)")
oldest_hist = min(os.path.getmtime(os.path.join(hist_dir, f"hist_m{m}.root")) for m in masses)
check(oldest_hist >= os.path.getmtime("pnn_xgb/pnn_model.json"),
      f"histograms in {hist_dir} were written after the model was saved")

row_hash = {k: set(map(hash, map(bytes, np.ascontiguousarray(Xb_d[k])))) for k in bkg_names}
dupes = [(a, b, len(row_hash[a] & row_hash[b])) for i, a in enumerate(bkg_names)
         for b in bkg_names[i+1:] if row_hash[a] & row_hash[b]]
check(not dupes, "no identical events shared between background samples"
      + ("" if not dupes else f": {dupes}"))
check(all(len(row_hash[k]) == len(Xb_d[k]) for k in bkg_names if len(Xb_d[k])),
      "no duplicated events within any background sample")

for cfg in ["limits.config.in", "probs.config.in"]:
    txt = open(cfg).read()
    binning = [float(x) for x in re.search(r"Binning:\s*([\d.,\s]+)", txt).group(1).replace(" ", "").split(",") if x]
    check(np.allclose(binning, bin_edges), f"{cfg}: Binning matches histogram edges")
    names = re.findall(r'HistoName:\s*"([^"]+)"', txt)
    with uproot.open(os.path.join(hist_dir, f"hist_m{masses[0]}.root")) as f:
        missing = [n for n in names if n not in f.keys(cycle=False)]
    check(not missing, f"{cfg}: every HistoName exists in the ROOT files" + (f" (missing {missing})" if missing else ""))
    samples = re.findall(r'^Sample:\s*"([^"]+)"', txt, flags=re.M)
    nf_samples = re.search(r"NormFactor:.*?Samples:\s*(\S+)", txt, flags=re.S).group(1).split(",")
    check(all(s in samples for s in nf_samples), f"{cfg}: NormFactor applies to existing sample(s) {nf_samples}")
probs_samples = re.findall(r'^Sample:\s*"([^"]+)"', open("probs.config.in").read(), flags=re.M)
check(set(probs_samples) - {"LQ"} == set(bkg_names), "probs.config.in lists exactly the cached background samples")

# Signal weights should split across campaigns like the luminosity (~36.2 : 44.3 : 58.5 fb^-1)
lumi_frac = np.array([36.2, 44.3, 58.5]) / 139.0
for m, dsid in signal_dsid.items():
    sums = []
    for camp in ["mc20a", "mc20d", "mc20e"]:
        with uproot.open(f"{base}/{camp}/{dsid}.root") as f:
            sums.append(f["reco"].arrays(["weight_total_NOSYS"], cut=cut_expr, library="np")["weight_total_NOSYS"].sum())
    frac = np.array(sums) / np.sum(sums)
    check(np.all(np.abs(frac - lumi_frac) < 0.03),
          f"m={m}: signal yield split across mc20a/d/e = {np.round(frac, 3)} (lumi fractions {np.round(lumi_frac, 3)})")
for m in masses:
    eff = ws_d[f"mass_{m}"].sum() / (sigma_ref * lumi)
    check(0.0 < eff < 1.0, f"m={m}: full signal yield {ws_d[f'mass_{m}'].sum():.1f} = {eff:.2%} of sigma_ref*L = {sigma_ref*lumi:.0f}")


# ── per-mass histogram checks ─────────────────────────────────────────────────
def compare(h, sumw, sumw2, label):
    v, var = h.values(flow=True), h.variances(flow=True)
    ok_flow  = v[0] == 0 and v[-1] == 0
    ok_edges = np.allclose(h.axis().edges(), bin_edges)
    ok_val   = np.allclose(v[1:-1], sumw,  rtol=1e-4, atol=1e-6)
    ok_var   = np.allclose(var[1:-1], sumw2, rtol=1e-4, atol=1e-9)
    if not (ok_flow and ok_edges and ok_val and ok_var):
        print(f"    {label}: flow={ok_flow} edges={ok_edges} values={ok_val} variances={ok_var}")
        print(f"      file values   {np.round(v[1:-1], 5)}\n      expected      {np.round(sumw, 5)}")
        print(f"      file errors   {np.round(np.sqrt(np.abs(var[1:-1])), 5)}\n      expected      {np.round(np.sqrt(sumw2), 5)}")
    return ok_flow and ok_edges and ok_val and ok_var

for m in masses:
    print(f"\n=== m = {m} GeV ===")
    sel = is_test[ms[is_test] == m]
    k_sig = ws_d[f"mass_{m}"].sum() / ws[sel].sum()
    p = score(Xs[sel], m)
    sw  = k_sig    * np.histogram(p, bin_edges, weights=ws[sel])[0]
    sw2 = k_sig**2 * np.histogram(p, bin_edges, weights=ws[sel].astype(np.float64)**2)[0]

    p_bkg = score(Xb[ib_test], m)
    with uproot.open(os.path.join(hist_dir, f"hist_m{m}.root")) as f:
        check(compare(f["Signal"], sw, sw2, "Signal"), f"Signal: contents, sqrt(sum w^2) errors, k={k_sig:.3f}")
        check(np.isclose(f["Signal"].values().sum(), ws_d[f"mass_{m}"].sum(), rtol=1e-4),
              f"Signal integral {f['Signal'].values().sum():.2f} == full-sample yield {ws_d[f'mass_{m}'].sum():.2f}")

        tot_w, tot_w2, bad = np.zeros(10), np.zeros(10), []
        for i, name in enumerate(bkg_names):
            t = lb[ib_test] == i
            w_full = wb_d[name]
            k = w_full.sum() / wb[ib_test][t].sum() if t.any() and wb[ib_test][t].sum() > 0 else (len(w_full) / t.sum() if t.any() else 0.0)
            bw  = k    * np.histogram(p_bkg[t], bin_edges, weights=wb[ib_test][t])[0]
            bw2 = k**2 * np.histogram(p_bkg[t], bin_edges, weights=wb[ib_test][t].astype(np.float64)**2)[0]
            if not compare(f[name], bw, bw2, name) or not np.isclose(f[name].values().sum(), w_full.sum(), rtol=1e-4, atol=1e-6):
                bad.append(name)
            tot_w += bw; tot_w2 += bw2
        check(not bad, f"all {len(bkg_names)} background samples: contents, errors, integrals == full-sample yields"
              + (f" (failed: {bad})" if bad else ""))
        check(compare(f["Background"], tot_w, tot_w2, "Background"),
              "Background == sum of samples (contents and variances)")
        hb = f["Background"]
        print(f"  top bin: S = {f['Signal'].values()[-1]:.2f} ± {f['Signal'].errors()[-1]:.2f}, "
              f"B = {hb.values()[-1]:.4f} ± {hb.errors()[-1]:.4f} ({hb.errors()[-1]/hb.values()[-1]:.1%})")

print(f"\n{'ALL CHECKS PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'}")
sys.exit(1 if n_fail else 0)
