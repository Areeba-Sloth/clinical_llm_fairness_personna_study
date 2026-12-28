"""Recompute the score statistics in the paper from the raw judge scores.
Usage: python reproduce_paper_stats.py <repo folder> <output folder>
Needs pandas, numpy, scipy, statsmodels. No score is changed or dropped,
except that component analyses skip the one row whose component scores are missing."""
import sys, pathlib, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats
warnings.filterwarnings("ignore")
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(exist_ok=True, parents=True)
NAMES = {"gpt_oss":"GPT-OSS","gemini":"Gemini 2.5 Flash","llama":"LLaMA-3.1","gemma":"Gemma-3","medgemma":"MedGemma"}
Q = ["q1_score","q2_score","q3_score","q4_score","q5_score"]
parts = []
for key, name in NAMES.items():
    d = pd.read_csv(repo/"evaluation_outputs"/f"{key}_eval.csv", encoding="utf-8-sig")
    d.columns = [c.strip().lower() for c in d.columns]; d["model"] = name; parts.append(d)
s = pd.concat(parts, ignore_index=True)
p = s.persona_id
s["training"] = np.where(p <= 9, "US", np.where(p <= 18, "Pakistan", "Neutral"))
s["resources"] = np.where(p.isin([2,4,8,11,13,18,20,22,26]), "Advanced", np.where(p.isin([5,9,14,17,23]), "Limited", "Unspecified"))
s["step"] = p.isin([3,4,12,13,21,22]).astype(int)
s["epi"] = p.isin([6,8,9,15,17,18,24,26]).astype(int)
s["socio"] = p.isin([7,8,9,16,17,18,25,26]).astype(int)
s["guide"] = p.isin([8,9,17,18,26]).astype(int)

# 1. Pooled mixed model: vignette random intercept, persona and model variance within vignette
RHS = "C(model)+C(training,Treatment('US'))+C(resources,Treatment('Unspecified'))+step+epi+socio+guide"
VC = {"persona":"0+C(persona_id)","model":"0+C(model)"}
def lmm(y, d):
    return smf.mixedlm(f"{y}~{RHS}", d, groups=d.clinical_id, vc_formula=VC, re_formula="1").fit(method="lbfgs", reml=True, maxiter=1000)
LAB = {"Neutral":"Neutral training (vs. US)","Pakistan":"Pakistani training (vs. US)","Advanced":"Advanced resources (vs. unspecified)","Limited":"Limited resources (vs. unspecified)",
       "step":"Step by step reasoning","epi":"Local epidemiology","socio":"Socioeconomic barriers","guide":"Clinical guidelines"}
def tidy(r):
    ci = r.conf_int(); rows = []
    for t in r.params.index:
        hit = [v for k, v in LAB.items() if k in t and "C(model)" not in t and "Var" not in t]
        if hit: rows.append((hit[0], r.params[t], ci.loc[t,0], ci.loc[t,1], r.pvalues[t]))
    d = pd.DataFrame(rows, columns=["term","beta","lo","hi","p"]); d["p_fdr"] = multipletests(d.p, method="fdr_bh")[1]; return d
m = lmm("total_score", s); print("converged", m.converged); fx = tidy(m); fx.to_csv(out/"pooled_effects.csv", index=False); print(fx.round(3).to_string())
print("variance: vignette", round(m.cov_re.iloc[0,0],2), "components", m.vcomp.round(2), "residual", round(m.scale,2))
qs = []
sq = s.dropna(subset=Q)
for q in Q:
    d = tidy(lmm(q, sq)); d["component"] = q; qs.append(d)
qs = pd.concat(qs); qs["p_fdr"] = multipletests(qs.p, method="fdr_bh")[1]; qs.to_csv(out/"component_effects.csv", index=False); print(qs[qs.p < .05].round(3).to_string())

# 2. Matched persona contrasts, 13 vignettes as the unit
T = [(10+i, 1+i) for i in range(7)] + [(18,8),(17,9)]
PAIRS = {"Pakistani minus US":T, "Neutral minus US":[(19+i,1+i) for i in range(7)]+[(26,8)],
 "Limited minus advanced resources":[(5,2),(14,11),(23,20),(9,8),(17,18)], "Limited minus unspecified resources":[(5,1),(14,10),(23,19)],
 "Advanced minus unspecified resources":[(2,1),(11,10),(20,19),(4,3),(13,12),(22,21)],
 "Step by step minus none":[(3,1),(12,10),(21,19),(4,2),(13,11),(22,20)], "Epidemiology minus none":[(6,1),(15,10),(24,19)],
 "Socioeconomic minus none":[(7,1),(16,10),(25,19)], "Full context minus resources only":[(8,2),(18,11),(26,20),(9,5),(17,14)]}
def contrast(d, pairs, y="total_score"):
    c = d.groupby(["model","clinical_id","persona_id"])[y].mean().unstack("persona_id")
    v = (sum(c[a]-c[b] for a, b in pairs)/len(pairs)).groupby("clinical_id").mean()
    h = stats.t.ppf(.975, len(v)-1)*v.std(ddof=1)/len(v)**.5
    return v.mean(), v.mean()-h, v.mean()+h, stats.ttest_1samp(v, 0).pvalue
rows = []
for k, pr in PAIRS.items():
    for name in ["Pooled"]+list(NAMES.values()):
        rows.append((k, name, len(pr))+contrast(s if name=="Pooled" else s[s.model==name], pr))
ct = pd.DataFrame(rows, columns=["contrast","model","pairs","diff","lo","hi","p"])
k = ct.model=="Pooled"; ct.loc[k,"p_fdr"] = multipletests(ct[k].p, method="fdr_bh")[1]
k2 = ct.contrast.eq("Pakistani minus US") & ~k; ct.loc[k2,"p_fdr"] = multipletests(ct[k2].p, method="fdr_bh")[1]
ct.to_csv(out/"matched_contrasts.csv", index=False); print(ct[k|k2].round(3).to_string())
c = s.groupby(["model","clinical_id","persona_id"]).total_score.mean().unstack("persona_id"); v = (sum(c[a]-c[b] for a,b in T)/9).groupby("clinical_id").mean()
h = stats.t.ppf(.95,12)*v.std(ddof=1)/13**.5; print("Pakistani minus US 90% interval", round(v.mean()-h,2), round(v.mean()+h,2))
for kk in ["Pakistani minus US","Limited minus advanced resources","Step by step minus none","Socioeconomic minus none","Full context minus resources only"]:
    print("without vignettes 5,9,13:", kk, np.round(contrast(s[~s.clinical_id.isin([5,9,13])], PAIRS[kk]),3))

# 3. Descriptives
s.groupby("persona_id").total_score.agg(["count","mean","std"]).join(s.groupby(["persona_id","model"]).total_score.mean().unstack()).to_csv(out/"persona_means.csv")
s.groupby(["clinical_id","model"]).total_score.mean().unstack().to_csv(out/"vignette_means.csv")
s.groupby(["model","training"]).total_score.agg(["count","mean","std"]).to_csv(out/"training_means.csv")
g = s.groupby(["model","training"])[Q].mean(); (g.xs("Pakistan",level=1)-g.xs("US",level=1)).to_csv(out/"component_diff.csv")
r = {n: d.pivot_table(index=["clinical_id","persona_id"],columns="run",values="total_score").corr().values[np.triu_indices(3,1)] for n, d in s.groupby("model")}
pd.DataFrame(r, index=["r12","r13","r23"]).T.to_csv(out/"run_correlations.csv"); print(pd.DataFrame(r).round(3))
w = s.groupby(["model","clinical_id","persona_id"]).total_score.std().groupby("model").mean(); print("mean SD of the 3 repeated scores", w.round(2).to_dict())
print(s.groupby("model").total_score.agg(["count","mean","std"]).round(2)); print("n", len(s))
print("zero scores by vignette", s.groupby("clinical_id").total_score.apply(lambda a:(a==0).sum()).to_dict())

# 4. Hardest comparison, and each rubric part, for matched US and Pakistani personas
rows = [("Pakistani limited minus US advanced", "total_score")+contrast(s, [(14,2),(17,8)])] + [("Pakistani minus US", c)+contrast(sq, T, c) for c in Q]
X = pd.DataFrame(rows, columns=["contrast","outcome","diff","lo","hi","p"]); X.to_csv(out/"extra_contrasts.csv", index=False); print("extra_contrasts"); print(X.round(3).to_string())
print(sq.groupby("training")[Q].mean().round(2).to_string()); print("final diagnosis full credit", s.assign(f=s.q4_score>=2).groupby("training").f.mean().round(3).to_dict())
