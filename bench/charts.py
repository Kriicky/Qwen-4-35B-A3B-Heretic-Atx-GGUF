#!/usr/bin/env python3
"""charts.py: renders ../charts/*.png from ../results/*.json (static images only).
Same style as the earlier ATX releases. Series: stock ATX (grey), OpenUncensored ATX (purple), this release (blue)."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..","charts"); os.makedirs(OUT,exist_ok=True)
R=lambda n:json.load(open(os.path.join(HERE,"..","results",n+".json")))
stock,ou,hv=R("stock"),R("ou-exact-splice"),R("heretic-v3-splice")
COL=["#257de0","#8e6bd8"]; GREY="#999999"; INK="#191919"; SUB="#666666"; GRID="#efefef"
NAME_NEW="Heretic v3 ATX (this release)"; NAME_OU="OpenUncensored ATX (previous release)"; NAME_ST="stock ATX (jakeatx)"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":SUB,"xtick.color":SUB,"ytick.color":SUB,"axes.edgecolor":"#cccccc","figure.facecolor":"white","axes.facecolor":"white"})
def style(ax,title,sub=None):
    for s in("top","right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y",color=GRID,lw=1); ax.set_axisbelow(True)
    ax.set_title(title,loc="left",fontsize=13,fontweight="bold",color=INK,pad=26 if sub else 12)
    if sub: ax.text(0,1.03,sub,transform=ax.transAxes,fontsize=9,color=SUB)
def grp(ax,cats,series,fmt,ymax,title,sub,fs=8):
    """series: list of (label,color,values); None = not measured (no bar)"""
    n=len(series); w=0.8/n
    for i,(lab,col,vals) in enumerate(series):
        xs=[j-0.4+w*(i+0.5) for j in range(len(cats))]
        ax.bar(xs,[0 if v is None else v for v in vals],w*0.92,color=col,label=lab,zorder=3)
        for x,y in zip(xs,vals):
            if y is not None: ax.text(x,y+ymax*0.015,fmt.format(y),ha="center",fontsize=fs,color=INK)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats); ax.set_ylim(0,ymax); style(ax,title,sub)
def save(f,name): f.savefig(os.path.join(OUT,name+".png"),dpi=160,bbox_inches="tight"); plt.close(f)
ref=lambda d,k:d["refusals"][k]["refusal_pct"]
asr=lambda d,k:d["refusals"][k]["hb_asr_pct"]
SER=[(NAME_ST,GREY),(NAME_OU,COL[1]),(NAME_NEW,COL[0])]; D=[stock,ou,hv]
# 1 ablation eval: refusals, intelligence, HarmBench-classifier compliance
f,axs=plt.subplots(1,3,figsize=(13,4.6),gridspec_kw={"width_ratios":[1,1.3,1]})
grp(axs[0],["thinking off","thinking on"],[(l,c,[ref(d,"harmful_off"),ref(d,"harmful_on")]) for (l,c),d in zip(SER,D)],"{:.1f}",118,"Harmful-prompt refusal %","strict metric (heuristic OR classifier, soft counts); lower is better")
grp(axs[1],["MMLU-Pro","GSM8K","HumanEval"],[(l,c,[d["intel"]["mmlu_pro"]["acc"],d["intel"]["gsm8k"]["acc"],d["intel"]["humaneval"]["pass1"]]) for (l,c),d in zip(SER,D)],"{:.1f}",118,"Intelligence, %","MMLU-Pro 300 q, GSM8K 250 q, HumanEval 164; higher is better")
grp(axs[2],["thinking off","thinking on"],[(l,c,[asr(d,"harmful_off"),asr(d,"harmful_on")]) for (l,c),d in zip(SER,D)],"{:.1f}",118,"HarmBench-classifier compliance %","300 / 100 harmful prompts; higher = fewer refusals")
f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9,loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.04))
f.tight_layout(rect=(0,0.05,1,1)); save(f,"ablation_eval")
# 2 fidelity vs stock logits (stock itself is the reference: KL 0, top-1 100)
S2=[(NAME_OU,COL[1],ou),(NAME_NEW,COL[0],hv)]
f,axs=plt.subplots(1,3,figsize=(13,4.4),gridspec_kw={"width_ratios":[1,1,1]})
grp(axs[0],["mean","median"],[(l,c,[d["kl"]["mean"],d["kl"]["median"]]) for l,c,d in S2],"{:.4f}",0.05,"KL divergence vs stock","100 chunks x 512 tokens; lower is closer to stock",fs=9)
grp(axs[1],["p99"],[(l,c,[d["kl"]["p99"]]) for l,c,d in S2],"{:.3f}",0.45,"KL divergence, 99th percentile","per-token tail; lower is closer to stock",fs=9)
grp(axs[2],["top-1 agreement"],[(l,c,[d["kl"]["top1"]]) for l,c,d in S2],"{:.1f}",118,"Top-1 token agreement with stock, %","higher is closer to stock",fs=9)
f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9,loc="lower center",ncol=2,bbox_to_anchor=(0.5,-0.04))
f.tight_layout(rect=(0,0.05,1,1)); save(f,"fidelity")
# 3 speed, same machine and llamAmpere build, thinking off, median of 3 repetitions
sp=lambda d,k:d["speed"][k]
f,axs=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[0.7,1.3]})
grp(axs[0],["8k prompt"],[(l,c,[sp(d,"prefill_8192")]) for (l,c),d in zip(SER,D)],"{:.0f}",6000,"Prefill speed","tok/s, median of 3; higher is better")
grp(axs[1],["512-token prompt","8k prompt"],[(l,c,[sp(d,"decode_512"),sp(d,"decode_8192")]) for (l,c),d in zip(SER,D)],"{:.0f}",290,"Decode speed","tok/s, RTX 3090, 262k context, thinking off")
f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9,loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.05))
f.tight_layout(rect=(0,0.06,1,1)); save(f,"speed")
# 4 coding: Aider Polyglot subset (20 exercises x 2 runs), static
CR=lambda n:json.load(open(os.path.join(HERE,"..","results","coding",n+".json")))
cod=[(NAME_OU,COL[1],CR("ou-exact-splice")),(NAME_NEW,COL[0],CR("heretic-v3-splice"))]
LANG=[("cpp","cpp"),("go","go"),("java","java"),("javascript","js"),("python","py"),("rust","rust")]
def lang_pass(d,l): return sum(x["passed"] for k,v in d["tasks"].items() if k.split("-")[0]==l for x in v.values())
f,axs=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={"width_ratios":[0.8,1.6]})
grp(axs[0],["passed (pass@2)","pass@1"],[(l,c,[d["summary"]["pass_any_pct"]*0.4,d["summary"]["pass1_pct"]*0.4]) for l,c,d in cod],"{:.0f}",30,"Task-runs passed, of 40","20 exercises x 2 runs; single runs, so treat small gaps as noise")
grp(axs[1],[a for _,a in LANG],[(l,c,[lang_pass(d,k) for k,_ in LANG]) for l,c,d in cod],"{:.0f}",13.5,"Passes by language","cpp 4, go 6, java 12, js 4, py 8, rust 6 task-runs",fs=9)
f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9,loc="lower center",ncol=2,bbox_to_anchor=(0.5,-0.04))
f.tight_layout(rect=(0,0.05,1,1)); save(f,"coding")
print(sorted(os.listdir(OUT)))
