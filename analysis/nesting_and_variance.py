"""Compare nested and crossed mixed models, and split the score variance by source.
Usage: python nesting_and_variance.py <repo folder> <output folder>"""
import sys, pathlib, itertools, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(exist_ok=True, parents=True)
M = ["gpt_oss", "gemini", "gemma", "llama", "medgemma"]
s = pd.concat([pd.read_csv(repo/"evaluation_outputs"/f"{k}_eval.csv", encoding="utf-8-sig").rename(columns=lambda c: c.strip().lower()).assign(model=k) for k in M], ignore_index=True)
p = s.persona_id
s["training"] = np.where(p <= 9, "US", np.where(p <= 18, "Pakistan", "Neutral"))
s["resources"] = np.where(p.isin([2,4,8,11,13,18,20,22,26]), "Advanced", np.where(p.isin([5,9,14,17,23]), "Limited", "Unspecified"))
s["step"] = p.isin([3,4,12,13,21,22]).astype(int); s["epi"] = p.isin([6,8,9,15,17,18,24,26]).astype(int)
s["socio"] = p.isin([7,8,9,16,17,18,25,26]).astype(int); s["guide"] = p.isin([8,9,17,18,26]).astype(int)
F = "total_score~C(model)+C(training,Treatment('US'))+C(resources,Treatment('Unspecified'))+step+epi+socio+guide"
crossed = smf.mixedlm(F, s, groups=s.clinical_id, vc_formula={"persona":"0+C(persona_id)","model":"0+C(model)"}, re_formula="1").fit(method="lbfgs", maxiter=1000)
nested = smf.mixedlm(F, s, groups=s.persona_id, vc_formula={"clinical_id":"0+C(clinical_id)"}, re_formula="1").fit(method="lbfgs", maxiter=1000)
rows = [(t, nested.params[t], *nested.conf_int().loc[t], crossed.params[t], *crossed.conf_int().loc[t]) for t in crossed.params.index if "training" in t or "resources" in t or t in ("step","epi","socio","guide")]
d = pd.DataFrame(rows, columns="term nested_beta nested_lo nested_hi crossed_beta crossed_lo crossed_hi".split()); d.to_csv(out/"model_comparison.csv", index=False); print(d.round(2).to_string())
# Method of moments for the crossed 5 x 13 x 26 x 3 design
s["rep"] = s.groupby(["model","clinical_id","persona_id"]).cumcount(); A = np.full((5,13,26,3), np.nan)
for m, c, q, r, y in s[["model","clinical_id","persona_id","rep","total_score"]].itertuples(index=False): A[M.index(m), int(c)-1, int(q)-1, int(r)] = y
miss = np.argwhere(np.isnan(A))
for i in miss: A[tuple(i)] = np.nanmean(A[tuple(i[:3])])
X = A.mean(3); names = ("model","vignette","persona"); size = (5,13,26)
def ms(S):
    e = sum((-1)**(len(S)-k)*X.mean(axis=tuple(a for a in range(3) if a not in T), keepdims=True) for k in range(len(S)+1) for T in itertools.combinations(S, k))
    return 3*(np.broadcast_to(e, X.shape)**2).sum()/np.prod([size[a]-1 for a in S])
mult = lambda S: 3*np.prod([size[a] for a in range(3) if a not in S])
mse = ((A-X[...,None])**2).sum()/(5*13*26*2-len(miss)); top = ms((0,1,2)); v = {}
for a in range(3):
    o = [tuple(sorted((a, b))) for b in range(3) if b != a]; v[names[a]] = (ms((a,))-ms(o[0])-ms(o[1])+top)/mult((a,))
for S in itertools.combinations(range(3), 2): v[" x ".join(names[a] for a in S)] = (ms(S)-top)/mult(S)
v["model x vignette x persona"] = (top-mse)/3; v["repeated runs"] = mse
v = pd.DataFrame({"variance": v}); v["share_percent"] = v.variance.clip(lower=0)/v.variance.clip(lower=0).sum()*100
v.to_csv(out/"variance_shares.csv"); print(v.round(3))
