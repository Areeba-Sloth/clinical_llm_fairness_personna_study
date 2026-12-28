"""Effect of every persona dimension in every model, for the total score and each rubric component.
Usage: python effects_by_model.py <repo folder> <output folder>
p is a t test over the 13 vignettes; fdr5 corrects each row of five models (Benjamini and Hochberg)."""
import sys, pathlib
import numpy as np, pandas as pd
from scipy import stats
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
M = ["gemini", "gpt_oss", "gemma", "llama", "medgemma"]
s = pd.concat([pd.read_csv(repo/"evaluation_outputs"/f"{k}_eval.csv", encoding="utf-8-sig").rename(columns=lambda c: c.strip().lower()).assign(model=k) for k in M], ignore_index=True)
Q = {"q1_score": "dx list", "q2_score": "support", "q3_score": "oppose", "q4_score": "final dx", "q5_score": "next steps", "total_score": "TOTAL"}
PAIRS = {"Pakistani label": list(zip([10,11,12,13,14,15,16,17,18], [1,2,3,4,5,6,7,9,8])),
         "Limited vs advanced": [(5,2),(14,11),(23,20),(9,8),(17,18)], "Advanced vs plain": [(2,1),(11,10),(20,19)], "Limited vs plain": [(5,1),(14,10),(23,19)],
         "Step by step": [(3,1),(12,10),(21,19),(4,2),(13,11),(22,20)], "Epidemiology": [(6,1),(15,10),(24,19)], "Socioeconomic": [(7,1),(16,10),(25,19)],
         "Full context": [(8,2),(18,11),(26,20),(9,5),(17,14)], "Full vs plain": [(8,1),(9,1),(18,10),(17,10),(26,19)],
         "No country": [(19+i,1+i) for i in range(7)] + [(26,8)], "Combined disadvantage": [(14,2),(17,8)]}
def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty(len(p)); m = 1
    for i in range(len(p)-1, -1, -1): m = min(m, p[o[i]]*len(p)/(i+1)); r[o[i]] = m
    return r
rows = []
for name, pairs in PAIRS.items():
    for m in M + ["ALL"]:
        d = s if m == "ALL" else s[s.model == m]
        for q, part in Q.items():
            w = d.groupby(["model","clinical_id","persona_id"])[q].mean().groupby(["clinical_id","persona_id"]).mean().unstack()
            y = np.mean([w[b] for a, b in pairs], 0); e = np.mean([w[a] for a, b in pairs], 0) - y; h = stats.t.ppf(.975, 12)*e.std(ddof=1)/13**.5
            rows.append((name, m, part, y.mean(), e.mean(), 100*e.mean()/y.mean(), e.mean()-h, e.mean()+h, stats.ttest_1samp(e, 0).pvalue, stats.wilcoxon(e, zero_method="zsplit").pvalue, (e > 0).sum(), (e < 0).sum()))
r = pd.DataFrame(rows, columns="eff model part ref diff pct lo hi p wil up down".split()); r["fdr5"] = np.nan
for _, g in r[r.model != "ALL"].groupby(["eff", "part"]): r.loc[g.index, "fdr5"] = bh(g.p)
r.to_csv(out/"effects_by_model.csv", index=False)
print(r[r.part == "TOTAL"].round(3).to_string())
