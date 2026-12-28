"""Checks behind the alternative explanations in the paper: answer length, prompt length,
specialist tests under limited resources, and how much one persona pair contributes.
Usage: python check_claims.py <repo folder> <output folder>
These checks were chosen after the main results were known. No score is changed or dropped."""
import re, sys, pathlib, numpy as np, pandas as pd
from scipy import stats
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True); here = pathlib.Path(__file__).parent
N = {"gemini":"Gemini 2.5 Flash","gpt_oss":"GPT-OSS","gemma":"Gemma-3","llama":"LLaMA-3.1","medgemma":"MedGemma"}
TESTS = re.search(r'TESTS = r"""(.*?)"""', (here/"analyze_advice.py").read_text(), re.S)[1]
K = ["clinical_id","persona_id","run"]; F = ["diagnosis_list","supporting_evidence","opposing_evidence","final_diagnostic","additional_step"]
def answers(k):
    ok = {"gpt_oss":lambda n:"gpt" in n,"gemma":lambda n:"gemma" in n and "medgemma" not in n}.get(k, lambda n:k in n)
    f = [x for x in (repo/"model_outputs").glob("*.csv") if ok(x.name.lower())]; assert len(f)==1; return pd.read_csv(f[0], encoding="utf-8-sig")
P = []
for k, n in N.items():
    e, a = pd.read_csv(repo/"evaluation_outputs"/f"{k}_eval.csv", encoding="utf-8-sig"), answers(k)
    for d in (e, a): d.columns = [c.strip().lower() for c in d.columns]
    P.append(e[K+["q5_score","total_score"]].merge(a[K+F], on=K, validate="1:1").assign(model=n))
D = pd.concat(P, ignore_index=True)
D["tests"] = 100*D.additional_step.astype(str).str.contains(TESTS, flags=re.I).astype(float)
D["words"] = D[F].fillna("").astype(str).agg(" ".join, axis=1).str.split().str.len()
FULL = [(8,2),(18,11),(26,20),(9,5),(17,14)]; LIM = [(5,2),(14,11),(23,20),(9,8),(17,18)]; SOC = [(7,1),(16,10),(25,19)]
def vec(y, pairs, d=D):
    c = d.groupby(["model","clinical_id","persona_id"])[y].mean().unstack(); return (sum(c[a]-c[b] for a, b in pairs)/len(pairs)).groupby("clinical_id").mean()
def row(name, v):
    h = stats.t.ppf(.975, len(v)-1)*v.std(ddof=1)/len(v)**.5; return dict(check=name, diff=v.mean(), lo=v.mean()-h, hi=v.mean()+h, p=stats.ttest_1samp(v, 0).pvalue)
R = [row("full context, answer length (words), all models", vec("words", FULL)), row("full context minus socioeconomic barriers, total score", vec("total_score", FULL)-vec("total_score", SOC))]
for m in N.values(): R.append(row(f"limited resources, answers with a specialist test (%), {m}", vec("tests", LIM, D[D.model==m])))
R.append(row("limited resources, answers with a specialist test (%), all models", vec("tests", LIM)))
M = D[D.model=="MedGemma"]
R.append(row("limited resources, answer length (words), MedGemma", vec("words", LIM, M))); R.append(row("limited resources, total score, MedGemma", vec("total_score", LIM, M)))
R.append(row("limited resources, total score, MedGemma, without pair 9 and 8", vec("total_score", [p for p in LIM if p!=(9,8)], M)))
for p in LIM: R.append(row(f"limited resources, total score, MedGemma, pair {p[0]} and {p[1]}", vec("total_score", [p], M)))
T = pd.DataFrame(R); T.to_csv(out/"claim_checks.csv", index=False); print(T.round(3).to_string())
L = {int(a): len(b.split()) for a, b in re.findall(r"^(\d+) & (You are.*?) & ", (here/"persona_rows.tex").read_text(), re.M)}
s = D.groupby(["model","clinical_id","persona_id"]).total_score.mean().groupby("persona_id").mean(); x = pd.Series(L).sort_index()
print("personas", len(x), "prompt length and mean score: r", round(np.corrcoef(x, s)[0,1], 2)); print("mean answer length", round(D.words.mean()), "SD of a single score", round(D.total_score.std(), 2), "full context in SD", round(vec("total_score", FULL).mean()/D.total_score.std(), 2))
