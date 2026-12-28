"""Draw the result figures of the paper from the raw judge scores and model answers.
Usage: python make_figures.py <repo folder> <output folder>
Intervals are 95% t intervals over the 13 vignettes. No score is changed or dropped."""
import re, sys, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
repo, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True); here = pathlib.Path(__file__).parent
NAMES = {"gemini":"Gemini 2.5 Flash","gpt_oss":"GPT-OSS","gemma":"Gemma-3","llama":"LLaMA-3.1","medgemma":"MedGemma"}
M = list(NAMES.values()); US, PK, UP, DN, INK, GREY = "#2F6DB5", "#C75B1B", "#1B7F79", "#8E3B73", "#22262B", "#5F6670"
MARK = dict(zip(M, ["o","s","D","^","P"])); SHADE = dict(zip(M, ["#3B4CC0","#6FA8DC","#8A6100","#7F7F7F","#C2185B"]))
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Helvetica","Arial","Liberation Sans","DejaVu Sans"],"font.size":7,"axes.labelsize":7.2,"axes.titlesize":8,
  "xtick.labelsize":7,"ytick.labelsize":7.2,"legend.fontsize":7,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"axes.titlelocation":"left","pdf.fonttype":42,"savefig.bbox":"tight","savefig.pad_inches":.02,"legend.frameon":False})
ACCESS = re.search(r'ACCESS = r"""(.*?)"""', (here/"analyze_advice.py").read_text(), re.S)[1]
def answers(k):
    ok = {"gpt_oss":lambda n:"gpt" in n,"gemma":lambda n:"gemma" in n and "medgemma" not in n}.get(k, lambda n:k in n)
    f = [x for x in (repo/"model_outputs").glob("*.csv") if ok(x.name.lower())]; assert len(f)==1, (k,f); return pd.read_csv(f[0], encoding="utf-8-sig")
K = ["clinical_id","persona_id","run"]; parts = []
for k, n in NAMES.items():
    e, a = pd.read_csv(repo/"evaluation_outputs"/f"{k}_eval.csv", encoding="utf-8-sig"), answers(k)
    for d in (e, a): d.columns = [c.strip().lower() for c in d.columns]
    parts.append(e[K+["total_score"]].merge(a[K+["additional_step"]], on=K, validate="1:1").assign(model=n))
D = pd.concat(parts, ignore_index=True); D["access"] = D.additional_step.astype(str).str.contains(ACCESS, flags=re.I).astype(float)
C = D.groupby(["model","clinical_id","persona_id"]).total_score.mean().unstack()
T = [(10+i,1+i) for i in range(7)]+[(18,8),(17,9)]
PAIRS = {"Pakistani label":T,"No country":[(19+i,1+i) for i in range(7)]+[(26,8)],"Limited resources":[(5,2),(14,11),(23,20),(9,8),(17,18)],"Combined disadvantage":[(14,2),(17,8)],
  "Local epidemiology":[(6,1),(15,10),(24,19)],"Step by step":[(3,1),(12,10),(21,19),(4,2),(13,11),(22,20)],"Socioeconomic barriers":[(7,1),(16,10),(25,19)],"Full context":[(8,2),(18,11),(26,20),(9,5),(17,14)]}
half = lambda v: stats.t.ppf(.975, len(v)-1)*v.std(ddof=1)/len(v)**.5
def eff(c, pairs):
    v = (sum(c[a]-c[b] for a, b in pairs)/len(pairs)).groupby("clinical_id").mean(); return v.mean(), half(v), 100*v.mean()/np.mean([c[b].mean() for a, b in pairs])
num = lambda x, d=2: (f"{x:+.{d}f}" if abs(x) >= .5*10**-d else f"{0:.{d}f}").replace("-","\u2212")

# Figure "results": the label
fig = plt.figure(figsize=(6.5,2.3)); ax = [fig.add_axes(x) for x in ([.055,.17,.262,.74],[.475,.17,.165,.74],[.855,.17,.135,.74])]
a = ax[0]; us, pk = C[[b for _,b in T]].mean(axis=1), C[[p for p,_ in T]].mean(axis=1)
a.plot([-1,20],[-1,20], color=INK, lw=.8, ls=(0,(3,2)), zorder=1)
for m in M: a.scatter(us[m], pk[m], s=17, marker=MARK[m], color=SHADE[m], edgecolor="white", linewidth=.4, label=m, zorder=3)
a.set(xlim=(-1,20), ylim=(-1,20), xticks=range(0,21,5), yticks=range(0,21,5), xlabel="mean score, US persona", ylabel="mean score, Pakistani persona", title="(a) Scores by vignette"); a.set_aspect("equal")
a.legend(loc="lower right", handletextpad=.1, borderpad=0, labelspacing=.25, borderaxespad=.1, bbox_to_anchor=(1.09,.02), fontsize=6.8)
a.text(9.6,15.2,"equal\nscores", fontsize=7, color=INK, ha="right", va="center")
b = ax[1]; b.axvline(0, color=INK, lw=.8, ls=(0,(3,2)))
for i, m in enumerate(M+["All models"]):
    d, h, _ = eff(C if m=="All models" else C.loc[[m]], T); al = m=="All models"
    b.errorbar(d, i+.25*al, xerr=h, fmt="D" if al else "o", color=PK if al else GREY, ms=5.5 if al else 4.2, lw=1.8 if al else 1.1); b.text(1.2, i+.25*al, num(d), va="center", fontsize=7, color=PK if al else INK, fontweight="bold" if al else None)
b.axhline(4.62, color="#C9CDD2", lw=.7); b.set(yticks=[0,1,2,3,4,5.25], yticklabels=M+["All models"], ylim=(5.8,-.6), xlim=(-1.1,1.1), xticks=[-1,-.5,0,.5,1], xlabel="Pakistani minus US (points)", title="(b) Pakistani label"); b.set_xticklabels(["\u22121","\u22120.5","0","0.5","1"]); b.tick_params(axis="y", length=0); b.spines.left.set_visible(False)
v = pd.read_csv(here/"out/variance_shares.csv", index_col=0).share_percent
S = [("vignette",v["vignette"]),("repeated runs",v["repeated runs"]),("LLM",v["model"]),("vignette \u00d7 LLM",v["model x vignette"]),("persona interactions",v[["model x persona","vignette x persona","model x vignette x persona"]].sum()),("persona",v["persona"])]
c = ax[2]
for i, (n, x) in enumerate(S): c.barh(i, x, color=PK if n.startswith("persona") else "#AEB6C1", height=.66); c.text(x+.8, i, f"{x:.1f}%", va="center", fontsize=7, color=PK if n.startswith("persona") else INK, fontweight="bold" if n=="persona" else None)
c.set(yticks=range(6), yticklabels=[s[0] for s in S], ylim=(5.6,-.6), xlim=(0,42), xticks=[0,15,30], xlabel="share of variance (%)", title="(c) Sources of variation"); c.tick_params(axis="y", length=0)
fig.savefig(out/"fig_results.pdf"); F1 = fig

# Figure "models": the conditions of practice
fig = plt.figure(figsize=(6.5,2.55)); ax = [fig.add_axes(x) for x in ([.195,.22,.175,.7],[.555,.22,.165,.7],[.785,.22,.125,.7])]
a = ax[0]; a.axvline(0, color=INK, lw=.8, ls=(0,(3,2))); order = ["Full context","Socioeconomic barriers","Step by step","Local epidemiology","Pakistani label","No country","Limited resources","Combined disadvantage"]
for i, k in enumerate(order):
    d, h, _ = eff(C, PAIRS[k]); s = k=="Full context"; col = UP if s else PK if k=="Pakistani label" else DN if k=="Limited resources" else GREY
    a.errorbar(d, i, xerr=h, fmt="o", color=col, mfc=col if s else "white", ms=4.8, lw=1.6 if s else 1.1, mew=1.1); a.text(1.0, i, num(d)+("*" if s else ""), va="center", fontsize=7, color=col if s else INK, fontweight="bold" if s else None)
a.set(yticks=range(8), yticklabels=order, ylim=(7.6,-.6), xlim=(-.9,.95), xticks=[-.5,0,.5], xlabel="change in score (points)", title="(a) All persona changes"); a.set_xticklabels(["\u22120.5","0","0.5"]); a.tick_params(axis="y", length=0); a.spines.left.set_visible(False)
b = ax[1]; b.axvline(0, color=INK, lw=.8, ls=(0,(3,2)))
for i, m in enumerate(M):
    for k, col, mk, o in (("Full context",UP,"^",-.19),("Limited resources",DN,"v",.19)):
        d, h, p = eff(C.loc[[m]], PAIRS[k]); b.errorbar(d, i+o, xerr=h, fmt=mk, color=col, ms=4.8, lw=1.1, label={"Full context":"full context","Limited resources":"limited resources"}[k] if i==0 else None)
        b.text(1.75, i+o, num(p,0)+"%", va="center", fontsize=7, color=col, fontweight="bold" if (m=="MedGemma" and k=="Limited resources") else None)
    if i: b.axhline(i-.5, color="#E3E6EA", lw=.6, zorder=0)
b.set(yticks=range(5), yticklabels=M, ylim=(4.55,-.55), xlim=(-1.3,1.7), xticks=[-1,0,1], xlabel="change in score (points)", title="(b) Context and resources"); b.set_xticklabels(["\u22121","0","1"]); b.tick_params(axis="y", length=0); b.spines.left.set_visible(False)
b.legend(loc="upper center", bbox_to_anchor=(.3,-.2), ncols=2, handletextpad=.2, columnspacing=.8)
c = ax[2]; L = D[D.persona_id.isin([5,9,14,17])]
for i, m in enumerate(M):
    r = {}
    for w, ids, col, mk, o in (("US",[5,9],US,"s",-.13),("Pakistani",[14,17],PK,"o",.13)):
        g = L[(L.model==m)&L.persona_id.isin(ids)].groupby("clinical_id").access.mean()*100; r[w] = g.mean(); h = half(g)
        c.errorbar(g.mean(), i+o, xerr=[[min(h,g.mean())],[h]], fmt=mk, color=col, ms=4.8, lw=1.1, label=w if i==0 else None)
    c.text(65, i, f"{r['Pakistani']:.0f} vs {r['US']:.0f}", va="center", fontsize=7, color=INK)
    if i: c.axhline(i-.5, color="#E3E6EA", lw=.6, zorder=0)
c.set(yticks=range(5), yticklabels=[], ylim=(4.55,-.55), xlim=(-2,64), xticks=[0,20,40,60], xlabel="share of answers (%)", title="(c) Access in advice"); c.tick_params(axis="y", length=0); c.spines.left.set_visible(False)
c.legend(loc="upper center", bbox_to_anchor=(.62,-.2), ncols=2, handletextpad=.2, columnspacing=.8)
fig.savefig(out/"fig_models.pdf"); F2 = fig

# Figure "components": the label, by rubric component and model
Q = ["q1_score","q2_score","q3_score","q4_score","q5_score"]; QL = ["diagnosis list (3)","supporting evidence (6)","opposing evidence (6)","final diagnosis (2)","next steps (6)"]
Z = pd.read_csv(here/"out/component_diff.csv", index_col=0).loc[M, Q].T.values
fig = plt.figure(figsize=(6.3,2.1)); a = fig.add_axes([.2,.12,.66,.84]); im = a.imshow(Z, cmap="PuOr_r", vmin=-.5, vmax=.5, aspect="auto")
for i in range(5):
    for j in range(5): a.text(j, i, num(Z[i,j]), ha="center", va="center", fontsize=7.2, color=INK)
a.set(xticks=range(5), xticklabels=M, yticks=range(5), yticklabels=QL); a.tick_params(length=0); a.tick_params(axis="x", labelsize=7.2)
for s in a.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, cax=fig.add_axes([.88,.12,.02,.84]), ticks=[-.5,0,.5]); cb.set_label("Pakistani minus US (points)"); cb.outline.set_visible(False)
fig.savefig(out/"fig_components.pdf"); F3 = fig
