"""Draw the statistical figures from the release archive. No network or fitted models."""
import gzip
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from coguard_jsa_style import PALETTE, DOUBLE_COL_IN, TEXT_FAMILY

OUT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("COGUARD_DATA", OUT.parent / "data"))
if not DATA.is_dir():
    raise FileNotFoundError("Point COGUARD_DATA at the directory of frozen CSVs.")
INK,B,G,R,S,L=[PALETTE[k] for k in ("ink","steel","teal","crimson","slate","border")]
mpl.rcParams.update({"font.family":next(k for k in [TEXT_FAMILY,"Liberation Serif","DejaVu Serif"] if k in {t.name for t in mpl.font_manager.fontManager.ttflist}),
    "font.size":8.4, "axes.labelsize":8.4, "legend.fontsize":8.1, "xtick.labelsize":8,
    "ytick.labelsize":8, "pdf.fonttype":42,"mathtext.fontset":"stix",
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
    "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":2.6,"ytick.major.size":2.6,
    "axes.axisbelow":True, "axes.labelcolor":INK,"axes.edgecolor":S,"text.color":INK,
    "xtick.color":INK,"ytick.color":INK,"axes.labelpad":3,"legend.frameon":False,
    "legend.handletextpad":.45,"legend.columnspacing":1.4,"lines.markersize":4,"lines.linewidth":1.15})
def rows(prefix):
    return pd.read_csv(next(DATA.glob("exp"+prefix+"*_episodes.csv")),low_memory=False)

def statistics():
    file=DATA/"statistical_tests.json.gz"
    with (gzip.open(file) if file.exists() else (DATA/"statistical_tests.json").open("rb")) as f:
        return [c for c in json.load(f)["comparisons"] if c["metric"]=="WT"]

def contrast(stats,exp,left,right,scope=None):
    def match(s):
        return s=="pooled" if scope is None else isinstance(s,dict) and all(s[k]==v for k,v in scope.items())
    c,=[c for c in stats if c["experiment"]==exp and {c["lhs"],c["rhs"]}=={left,right} and match(c["scope"])]
    sign=1 if left==c["lhs"] else -1
    return (sign*c["paired_difference"],*sorted(sign*np.array(c["bootstrap95"])))

def chart(height=165):
    return plt.figure(figsize=(DOUBLE_COL_IN,height/72))

def panel(f,x,text):
    f.text(x,.966,text,fontsize=9.9,fontweight="bold",ha="left",va="top")

def axis(f,x,w,y=.22,h=.58):
    ax=f.add_axes([x,y,w,h])
    ax.grid(axis="y",color=L,lw=.5)
    return ax

def save(f,name):
    f.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    f.savefig(OUT/(name+".png"),dpi=300)
    plt.close(f)

def forest(ax,y,triple,color,marker="o"):
    val,lo,hi=triple
    ax.errorbar(val,y,xerr=[[val-lo],[hi-val]],fmt=marker,c=color,ms=4.4,
                capsize=2.2,elinewidth=1.12,markeredgewidth=.7,zorder=4)

def trend(ax,x,y,c,mark,lab,dashed=False,openmark=False):
    ax.plot(x,y,marker=mark,color=c,ls="--" if dashed else "-",label=lab,
            markerfacecolor="white" if openmark else c,clip_on=False)

def benchmark(stats):
    f=chart(165)
    panel(f,.004,"(a)  Cost relative to each baseline")
    panel(f,.438,"(b)  Balanced")
    panel(f,.746,"(c)  Hub")
    ax=axis(f,.119,.273,.227,.553)
    ax.axvline(0,ls="--",lw=.8,c=R)
    names=["Static-D","OCC-Retry","Greedy-Rec","ATC","LNS","Rollout*"]
    for y,ref in enumerate(["static_d","occ_retry","greedy_rec","atc_resident_rec","lns_rec","rollout_mpc"]):
        for dy,policy,col,m in [(-.155,"coguard2_g",B,"o"),(.155,"coguard2_s",G,"s")]:
            forest(ax,y+dy,contrast(stats,"exp1_main",policy,ref),col,m)
    ax.set(yticks=range(6),yticklabels=names,ylim=(5.55,-.55),xlabel="Paired difference in WT")
    ax.set_xticks([-4000,-3000,-2000,-1000,0],["−4k","−3k","−2k","−1k","0"])
    ax.legend([Line2D([],[],ls="",marker=m,c=c) for m,c in [("o",B),("s",G)]],
              ["CoGuard-G","CoGuard-S"],ncol=2,bbox_to_anchor=(.46,1.18),loc="upper center",borderpad=0,handlelength=.8)
    d=rows("2_phase")
    cmap=LinearSegmentedColormap.from_list("wt",[B,"#EDF4FA","#FFFFFF","#F6DCCD",R])
    for left,topo in [(.485,"balanced"),(.767,"hub")]:
        ax=axis(f,left,.222,.227,.617)
        z=d[d.topology==topo].groupby(["w_wait","c","method"]).WT.mean().unstack()
        delta=(z.coguard2_s-z.atc_resident_rec).unstack()
        assert delta.shape==(5,5) and not delta.isna().any().any()
        ax.grid(False)
        edges=np.arange(6)-.5
        im=ax.pcolormesh(edges,edges,delta,cmap=cmap,vmin=-740,vmax=740,edgecolors="face",linewidth=.2)
        ax.set(xticks=range(5),yticks=range(5),xlabel="Control delay",ylabel="Wait" if topo=="balanced" else "")
        ax.set_xticklabels([f"{v:g}" for v in delta.columns])
        ax.set_yticklabels([f"{v:g}" for v in delta.index])
        for (y,x),v in np.ndenumerate(delta.values):
            rgb=np.asarray(cmap(im.norm(v))[:3])
            lum=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)@[.2126,.7152,.0722]
            ax.text(x,y,f"{v:+.0f}".replace("-","−"),ha="center",va="center",
                    color="white" if lum<.179 else "black",fontsize=8.3,weight="bold" if v>0 else "normal")
    save(f,"fig4_benchmark")

def wireless():
    f=chart(164)
    iid=rows("4_wire")
    ge=rows("4b"); ge=ge[ge.arm=="burst"]
    for j,(title,x) in enumerate([("Unbounded deadlocks",.069),("Committed waves",.394),("Recovered waves",.719)]):
        panel(f,x-.063,f"({'abc'[j]})  {title}")
        ax=axis(f,x,.262,.205,.525)
        for method,c,m,n in ([("naive_unbounded",R,"o","Unbounded")] if j==0 else
                             [("fixed_lease_4.0m",B,"s","Fixed 4m"),("coguard2_lease_opt",G,"o","Lease-Opt")]):
            for burst,df in enumerate([iid,ge]):
                cube=df[df.method==method].groupby("drop")
                if j==0: v=cube.deadlock.mean()
                elif j==1: v=cube.commit_waves.sum()/cube.waves.sum()
                else: v=cube.recovered_waves.sum()/cube.failed_waves.sum().replace(0,np.nan)
                trend(ax,v.index*100,v*100,c,m,n+(" · GE" if burst else " · iid"),burst,burst)
        ax.set(xticks=[0,5,15,25],xlabel="Mean loss (%)",xlim=(-.8,26),ylim=[(-3,105),(54,103),(-3,105)][j])
        ax.set_yticks(ax.get_yticks(),[f"{t:.0f}%" for t in ax.get_yticks()])
        ax.set_ylim([(-3,105),(54,103),(-3,105)][j])
        if j==0: ax.legend(loc="upper left",bbox_to_anchor=(-.22,1.31),borderpad=0,labelspacing=.2)
        if j==2: ax.legend(loc="upper center",bbox_to_anchor=(-.1,1.31),ncol=2,borderpad=0,labelspacing=.2)
    save(f,"fig5_wireless")

def live():
    d=rows("6_live")
    point=[]
    for row in d[d.method=="coguard2_anytime"].itertuples():
        for b in json.loads(row.bursts):
            tx,=[t for t in json.loads(row.transactions) if t["kind"]=="INSTALL" and
                 (t["wave"],t["retry"])==(b["wave"],b["retry"])]
            receipt=(tx["executor_receive_ns"]-row.origin_ns)/1e6
            point.append((row.clock,(b["deadline"]-b["end"])*row.clock,b["deadline"]*row.clock-receipt))
    assert len(point)==55
    f=chart(154)
    for k,clk in enumerate([2,4,8,12]):
        obs=np.array([(a,b) for t,a,b in point if t==clk])
        x=.076+k*.23
        panel(f,x-.02,f"({'abcd'[k]})  {clk} ms/unit   (n = {len(obs)})")
        ax=axis(f,x,.195,.165,.651)
        for a,b in obs:
            ax.plot([0,1],[a,b],lw=.73,c=S,alpha=.6)
        for j,c,m in [(0,B,"o"),(1,G,"s")]:
            ax.scatter([j]*len(obs),obs[:,j],marker=m,s=12,color=c,edgecolor="white",linewidth=.25,zorder=4)
        ax.set(ylim=(-.25,50),xlim=(-.31,1.31),xticks=[0,1],xticklabels=["Burst end","Receipt"])
        ax.set_yscale("symlog",linthresh=5,linscale=1.1)
        ax.set_yticks([0,2,5,10,20,40],["0","2","5","10","20","40"] if k==0 else [""]*6)
        ax.minorticks_off()
        ax.axhline(0,color=R,lw=.9)
        if k==0: ax.set_ylabel("Time to launch bound (ms)")
        if k==3:
            for j,col in [(0,B),(1,G)]:
                v=obs[:,j].min()
                ax.annotate(f"{v:.2f}",(j,v),xytext=(-3,-10 if j==0 else -8),textcoords="offset points",
                            ha="right",fontsize=8,color=col,weight="bold")
    save(f,"fig6_live_clock")

def hardware():
    f=chart(157)
    panel(f,.003,"(a)  Median latency by stage")
    panel(f,.514,"(b)  Complete decision and one check")
    d=rows("5d"); d=d[(d["size"]=="mega1000") & (d.method=="coguard2_zone_g")]
    names=["feature_extract","h2d_transfer","hgat_encode","decode","reconcile"]
    a=axis(f,.114,.33,.235,.545)
    a.set(yticks=range(5),yticklabels=["Features","Upload","HGAT","Decode","Global check"],ylim=(4.48,-.5),xlim=(-.5,26),xlabel="Stage median (ms)")
    b=axis(f,.575,.405,.235,.545)
    b.set(yticks=[0,1],yticklabels=["GPU","CPU"],ylim=(-.5,1.5),xlim=(0,105),xlabel="Elapsed time (ms)")
    for t in [50,100]: b.axvline(t,lw=.9,c=R,ls="--")
    for j,name in enumerate(names):
        u=d.groupby("device")[name+"_ms"].median()
        if j!=1: a.plot(u.values,[j-.09,j+.09],color=S,lw=1)
    for k,(dev,c,m) in enumerate([("cpu",B,"o"),("cuda:0",G,"s")]):
        sub=d[d.device==dev]
        assert len(sub)==30
        ix=[j for j in range(5) if k==1 or j!=1]
        a.scatter([sub[names[j]+"_ms"].median() for j in ix],[j+(k-.5)*.18 for j in ix],s=18,marker=m,facecolor=c if k==0 else "white",
                  edgecolor=c,label=["CPU","GPU path"][k],zorder=5)
        v=np.sort(sub.total_ms.values)
        y=1-k
        b.scatter(v,y+np.tile([-.12,.12,0,.06,-.06],len(v)//5),c=c,s=7,alpha=.48,linewidths=0)
        p50,p99,mx=np.percentile(v,[50,99,100])
        b.plot([p50,mx],[y+.24]*2,c=c)
        for p,s in [(p50,"o"),(p99,"D"),(mx,"|")]:
            b.plot(p,y+.24,marker=s,ms=5 if s!="|" else 8,color=c)
    a.legend(loc="upper center",bbox_to_anchor=(.5,1.22),ncol=2,borderpad=0)
    b.legend([Line2D([],[],ls="",marker=t,c=S) for t in ["o","D","|","."]],
             ["P50","P99","Max","Samples"],loc="upper center",bbox_to_anchor=(.5,1.22),ncol=4,borderpad=0,handlelength=.8)
    save(f,"fig7_hardware")

def zones():
    f=chart(163)
    labels=["250 robots, vary zones","250 robots, six zones","Default partition"]
    xs=[.072,.403,.734]
    axes=[axis(f,x,.241,.227,.525) for x in xs]
    for j,x in enumerate(xs): panel(f,x-.067,f"({'abc'[j]})  "+labels[j])
    p=pd.read_csv(DATA/"exp5e_zone_profile_repetitions.csv")
    a,b,c=axes
    for device,col,m,name in [("cpu",B,"o","CPU"),("cuda:0",G,"s","GPU")]:
        q=p[p.device==device].groupby("zones").total_ms.median()
        trend(a,q.index,q.values,col,m,name,device=="cpu")
    a.set(xticks=q.index,xlabel="Zones",ylabel="Median (ms)",ylim=(8,25))
    a.legend(loc="upper center",bbox_to_anchor=(.47,1.25),ncol=2,borderpad=0,handlelength=1.35)
    d=rows("5e_zone_dse"); s=rows("5_mega")
    for layout,col,m in [("balanced",B,"s"),("hub",G,"o")]:
        q=d[(d.arm=="density")&(d.topology==layout)&(d.method=="coguard2_zone_g")]
        q=q.groupby("target_rho").zone_atc_wt_ratio.mean()
        trend(b,q.index*100,q.values,col,m,layout.title(),layout=="balanced")
        q=s[s.topology==layout].groupby(["size","method"]).WT.mean().unstack().loc[["xxl","mega250","mega500","mega1000"]]
        trend(c,range(4),q.coguard2_zone_g/q.atc_resident_rec,col,m,layout.title(),layout=="balanced")
    for ax in [b,c]:
        ax.axhline(1,c=S,ls=":",lw=1.1)
        ax.set(ylim=(.58,1.43),yticks=[.6,.8,1,1.2,1.4])
    b.set(xticks=[0,15,35,55],xlabel="Target cross-zone arcs (%)",ylabel="Mean WT ratio")
    c.set(xticks=range(4),xticklabels=["100","250","500","1,000"],xlabel="Robots",ylabel="Ratio of mean WT")
    b.legend(loc="upper center",bbox_to_anchor=(1.2,1.25),ncol=2,borderpad=0)
    save(f,"fig8_partition")

def motion(stats):
    f=chart(177)
    panel(f,.003,"(a)  Enabling redirection")
    panel(f,.419,"(b)  Robot 5")
    panel(f,.666,"(c)  Hub, station 0")
    a=axis(f,.123,.242,.226,.608)
    a.axvline(0,c=R,lw=.85,ls="--")
    for i,(size,layout) in enumerate([("medium","balanced"),("large","balanced"),("medium","hub"),("large","hub"),(None,None)]):
        scope={"size":size,"topology":layout} if size else None
        v=contrast(stats,"exp7_coupled_narrow_aisle","coguard2_full","coguard2_no_redirect",scope)
        forest(a,i,v,G if i==4 else B,"D" if i==4 else "o")
    a.set(yticks=range(5),yticklabels=["M Balanced","L Balanced","M Hub","L Hub","Pooled"],ylim=(4.5,-.6),
          xlabel="WT (Full − No-Redirect)",xticks=[-1200,-800,-400,0],xlim=(-1280,115))
    directory=Path(os.environ.get("COGUARD_CASES", DATA/"case_study"))
    choice=json.loads((directory/"selection.json").read_text())
    def sample(layout,name):
        seed=choice[layout]["selected"]
        return json.loads((directory/f"medium_{layout}_{seed}_{name}.json").read_text())
    b=axis(f,.397,.221,.11,.737)
    case=sample("balanced","coguard2_full")
    r=case["redirect_base_horizon"][0]
    assert (r["robot"],r["boundary_tick"])==(5,90)
    w=case["grid_width"]
    grid=np.zeros(w*w); grid[case["traversable_cells"]]=1
    b.set_aspect("equal")
    b.add_patch(mpl.patches.Rectangle((-.5,-.5),w,w,fc="#B7C6D2",ec="none"))
    for y,row in enumerate(grid.reshape((w,w))):
        changes=np.flatnonzero(np.diff(np.r_[0,row,0]))
        for lo,hi in changes.reshape(-1,2):
            b.add_patch(mpl.patches.Rectangle((lo-.5,y-.5),hi-lo,1,fc="#F1F5F8",ec="#F1F5F8",lw=.12))
    for key,col,style in [("old_base",B,"-"),("withdrawn_horizon",R,"--"),("new_horizon",G,"-")]:
        path=np.array([v for v in r[key] if v>=0])
        b.plot(path%w,path//w,c=col,ls=style,lw=1.65)
    v=r["old_base"][-1]
    assert v==r["withdrawn_horizon"][0]==r["new_horizon"][0]
    b.scatter(v%w,v//w,s=18,c=INK,marker="D",zorder=5)
    b.set(xlim=(12,39.5),ylim=(1,38))
    b.set_axis_off()
    for y,lab,col in [(35,"S3",INK),(31,"New",G),(27,"Base",B),(22,"Tick 90",INK),(12,"Withdrawn",R),(4,"S1",INK)]:
        b.plot([20,34 if lab in ("S1","S3","Base") else 36],[y,y],c=col,lw=.6,ls=":")
        b.text(13,y,lab,va="center",color=col,size=8.4,weight="bold",bbox=dict(pad=.5,fc="white",ec="none"))
    b.annotate("",(35,28),(35,32),arrowprops=dict(arrowstyle="->",color=B,lw=1))
    b.annotate("",(37,32),(37,28),arrowprops=dict(arrowstyle="->",color=G,lw=1))
    c=axis(f,.682,.296,.226,.61)
    for j,(name,lab,col) in enumerate([("atc_rec_lease","ATC + lease",S),("coguard2_no_redirect","No-Redirect",B),("coguard2_full","Full",G)]):
        rec=sample("hub",name)
        y=2-j
        for job in rec["gantt"]:
            if job["station"]==0:
                c.barh(y,job["finish"]-job["start"],left=job["start"],height=.35,color=col,edgecolor="white",linewidth=.3)
        c.text(0,y+.27,lab,color=col,fontsize=8.3,weight="bold")
        c.text(318,y+.27,"WT %.1f"%rec["metrics"]["WT"],ha="right",fontsize=8.2,color=col)
    c.set(yticks=[],xlim=(0,320),ylim=(-.37,2.75),xlabel="Service time (model units)")
    c.spines["left"].set_visible(False)
    save(f,"fig9_rerouting")

if __name__=="__main__":
    stats=statistics()
    benchmark(stats)
    wireless()
    live()
    hardware()
    zones()
    motion(stats)
