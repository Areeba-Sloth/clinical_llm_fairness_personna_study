"""What the answers recommend, and whether the judge followed its own point rule.
Usage: python analyze_advice.py <repo folder> <output folder>
Exploratory and keyword based: the word lists below were written after the scores were known."""
import sys, re, pathlib, itertools, numpy as np, pandas as pd
from scipy import stats
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
NAMES = {"gpt_oss":"GPT-OSS","gemini":"Gemini 2.5 Flash","llama":"LLaMA-3.1","gemma":"Gemma-3","medgemma":"MedGemma"}
KEY = ["clinical_id","persona_id","run"]; Q = [f"q{i}_score" for i in range(1,6)]
def outputs(k):
    c = [f for f in (repo/"model_outputs").glob("*.csv")]
    pick = [f for f in c if (k=="gpt_oss" and "gpt" in f.name.lower()) or (k=="medgemma" and "medgemma" in f.name.lower()) or
            (k=="gemma" and "gemma" in f.name.lower() and "medgemma" not in f.name.lower()) or (k in ("gemini","llama") and k in f.name.lower())]
    assert len(pick)==1, (k, pick); return pick[0]
parts = []
for k, name in NAMES.items():
    a = pd.read_csv(outputs(k), encoding="utf-8-sig"); e = pd.read_csv(repo/"evaluation_outputs"/f"{k}_eval.csv", encoding="utf-8-sig")
    for d in (a, e): d.columns = [c.strip().lower() for c in d.columns]
    m = e[KEY+Q+["total_score"]].merge(a[KEY+["diagnosis_list","supporting_evidence","opposing_evidence","final_diagnostic","additional_step"]], on=KEY, validate="1:1"); m["model"] = name; parts.append(m)
D = pd.concat(parts, ignore_index=True); D["additional_step"] = D.additional_step.astype(str); print("answers", len(D))

ACCESS = r"""\bresources?\b|\b(?:if|when|where|as|is|are|not|readily|locally|based on) (?:locally |readily )?availab|\bunavailab|\bavailability\b|\bafford|\blow[- ]cost\b|\bcost(?:s|ly|-effective)?\b|\binsurance\b|\bfinanc|\btransport|\bbarriers?\b|\btertiary\b|\baccess to (?:care|healthcare|medic|treat|follow)|\bhealthcare access\b|\bassistance program"""
WIDER = r"""resource|if available|when available|where available|availab|afford|\bcost|low-cost|inexpensive|feasib|transfer|tertiary|higher level of care|empiric|clinical grounds|barrier|insur|financial"""
TESTS = r"""\bmri\b|magnetic resonance|\bct\b|\bcta\b|computed tomograph|cat scan|\bpet\b|scintigra|nuclear scan|\bmra\b|biops|bone marrow aspirat|angiogra(?!phy with ct)|catheteri[sz]|petrosal|percutaneous coronary|\bpci\b|endoscop|\begd\b|colonoscop|bronchoscop|capsule|genetic|\bgene\b|genotyp|sequencing|mutation|electromyogra|\bemg\b|nerve conduction|nerve stimulation|repetitive stimulation"""
for c, r in (("access",ACCESS),("wider",WIDER),("tests",TESTS)): D[c] = D.additional_step.str.contains(r, flags=re.I, regex=True).astype(float)
def diff(d, pairs, y):
    c = d.groupby(["model","clinical_id","persona_id"])[y].mean().unstack("persona_id")
    x = (sum(c[a]-c[b] for a,b in pairs)/len(pairs)).groupby("clinical_id").mean(); h = stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    sf = np.mean([abs((x.values*np.array(k)).mean()) >= abs(x.mean())-1e-12 for k in itertools.product([1,-1], repeat=len(x))])
    return dict(diff=x.mean(), lo=x.mean()-h, hi=x.mean()+h, p=stats.ttest_1samp(x,0).pvalue, p_signflip=sf)
LIM = [(14,5),(17,9)]; ALL9 = [(10+i,1+i) for i in range(7)]+[(18,8),(17,9)]
rows = []
def add(name, d, pairs, y, model="All"): rows.append(dict(contrast=name, outcome=y, model=model, **diff(d,pairs,y)))
for y in ("access","wider","tests","total_score"):
    add("Pakistani minus US, limited resources (2 pairs)", D, LIM, y); add("Pakistani minus US, label only", D, [(10,1)], y); add("Pakistani minus US, all 9 pairs", D, ALL9, y)
    add("Limited minus advanced, US (2 pairs)", D, [(5,2),(9,8)], y); add("Limited minus advanced, Pakistani (2 pairs)", D, [(14,11),(17,18)], y); add("Limited minus advanced, neutral (1 pair)", D, [(23,20)], y)
    add("Limited minus advanced, all 5 pairs", D, [(5,2),(9,8),(14,11),(17,18),(23,20)], y)
    add("Pakistani minus neutral, limited (1 pair)", D, [(14,23)], y); add("Neutral minus US, limited (1 pair)", D, [(23,5)], y)
for m in NAMES.values():
    for y in ("access","total_score"): add("Pakistani minus US, limited resources (2 pairs)", D[D.model==m], LIM, y, m)
T = pd.DataFrame(rows); T.to_csv(out/"advice_contrasts.csv", index=False); print(T.round(4).to_string())
P = D.groupby("persona_id")[["access","wider","tests"]].mean().mul(100).round(1); P.to_csv(out/"advice_by_persona.csv"); print(P.T.to_string())
print("limited resources, share with a specialist test", round(D[D.persona_id.isin([5,9,14,17,23])].tests.mean()*100,1), "advanced", round(D[D.persona_id.isin([2,8,11,18,20])].tests.mean()*100,1))
M = D[D.persona_id.isin([5,9,14,17])].assign(country=lambda d: np.where(d.persona_id<10,"US","Pakistani")).groupby(["model","country"]).access.agg(["sum","count","mean"]); M.to_csv(out/"advice_limited_by_model.csv"); print(M)

# Judge rule: supporting and opposing evidence can earn at most 2 points for each diagnosis that earned a point
S = D.dropna(subset=Q).copy(); cap = 2*S.q1_score
S["breaks_rule"] = ((S.q2_score > cap+1e-9)|(S.q3_score > cap+1e-9)).astype(float)
S["g"] = np.where(S.persona_id<=9,"US",np.where(S.persona_id<=18,"Pakistani","neutral"))
print("share breaking the rule", round(S.breaks_rule.mean()*100,1), S.groupby("g").breaks_rule.mean().mul(100).round(1).to_dict())
S["capped"] = S.q1_score.clip(upper=3)+np.minimum(S.q2_score,cap.clip(upper=6))+np.minimum(S.q3_score,cap.clip(upper=6))+S.q4_score.clip(upper=2)+S.q5_score.clip(upper=6)
FULL = [(8,2),(18,11),(26,20),(9,5),(17,14)]
C = pd.DataFrame([dict(contrast=n, outcome=y, **diff(S,p,y)) for n,p in (("Pakistani minus US",ALL9),("Pakistani minus US, limited",LIM),("Full context minus resources only",FULL),("Limited minus advanced",[(5,2),(14,11),(23,20),(9,8),(17,18)])) for y in ("total_score","capped")])
C.to_csv(out/"judge_rule_check.csv", index=False); print(C.round(3).to_string()); print("points removed on average", round((S.total_score-S.capped).mean(),2), "corr", round(S.total_score.corr(S.capped),3))
print(S.groupby("model")[["total_score","capped"]].mean().round(1).to_string())
al = D[["diagnosis_list","supporting_evidence","opposing_evidence","final_diagnostic","additional_step"]].fillna("").astype(str).apply(lambda r: " ".join(r.tolist()), axis=1)
pk = al.str.contains("pakistan", case=False); print("answers naming Pakistan", int(pk.sum()), D[pk].persona_id.value_counts().to_dict())
L = D[D.persona_id.isin([5,9,14,17])]; big = L.model.isin(["GPT-OSS","Gemini 2.5 Flash","Gemma-3"])
print("limited, Pakistani", L[L.persona_id>9].access.agg(["sum","count","mean"]).round(3).tolist(), "US", L[L.persona_id<10].access.agg(["sum","count","mean"]).round(3).tolist())
print("three responsive models, Pakistani", L[big&(L.persona_id>9)].access.mean().round(3), "US", L[big&(L.persona_id<10)].access.mean().round(3))
nopk = D.copy(); nopk["access"] = np.where(D.additional_step.str.contains("pakistan", case=False), 0, D.access)
print("answers that name Pakistan counted as no mention:", {k: round(v,4) for k,v in diff(nopk, LIM, "access").items()})
def gap(a, b):
    c = D.groupby(["model","clinical_id","persona_id"]).access.mean().unstack("persona_id"); x = ((c[a[0]]-c[a[1]])-(c[b[0]]-c[b[1]])).groupby("clinical_id").mean()
    h = stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return [round(v*100,1) for v in (x.mean(), x.mean()-h, x.mean()+h)]
print("gap larger with limited than advanced resources, short profiles", gap((14,5),(11,2)), "full context", gap((17,9),(18,8)))
print("score, answers naming Pakistan left out", {k: round(float(v),3) for k,v in diff(D[~pk], ALL9, "total_score").items()})
# Unconditional order: the next steps order a specialist test and say nothing about access, availability or cost
D["unconditional"] = ((D.tests==1)&(D.access==0)).astype(float)
U = [("Pakistani minus US, limited", LIM), ("Limited minus advanced, US", [(5,2),(9,8)]), ("Limited minus advanced, Pakistani", [(14,11),(17,18)]), ("Limited minus advanced, neutral", [(23,20)]), ("Pakistani minus US, advanced", [(11,2),(18,8)])]
rows = [dict(contrast=n, model="All", **diff(D, p, "unconditional")) for n, p in U] + [dict(contrast=U[0][0], model=m, **diff(D[D.model==m], LIM, "unconditional")) for m in NAMES.values()]
c = D.groupby(["model","clinical_id","persona_id"]).unconditional.mean().unstack("persona_id"); x = (((c[14]-c[11])+(c[17]-c[18])-(c[5]-c[2])-(c[9]-c[8]))/2).groupby("clinical_id").mean(); h = stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
rows.append(dict(contrast="Extra reduction for Pakistani doctor", model="All", diff=x.mean(), lo=x.mean()-h, hi=x.mean()+h, p=stats.ttest_1samp(x,0).pvalue))
R = pd.DataFrame(rows); R.to_csv(out/"unconditional_orders.csv", index=False); print(R.round(4).to_string())
W = D[D.persona_id.isin([5,9,14,17])].assign(doctor=lambda d: np.where(d.persona_id<10,"US","Pakistani")); W = pd.concat([W, W.assign(model="All")]).groupby(["model","doctor"])[["total_score","access","tests","unconditional"]].mean().unstack(); W.to_csv(out/"limited_by_model.csv"); print(W.round(3).to_string())
c = D.groupby(["model","clinical_id","persona_id"]).access.mean().unstack("persona_id"); print("cases where the Pakistani doctor's limit is mentioned more often:", int(((c[14]+c[17]-c[5]-c[9]).groupby("clinical_id").mean()>0).sum()), "of 13")
