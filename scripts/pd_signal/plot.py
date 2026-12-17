"""Plot verified single-session samples. Usage: python plot.py path/to/main3."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
path=Path(sys.argv[1])
for name in ["Microsoft YaHei","Noto Sans CJK SC","SimHei"]:
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=name
        break
plt.rcParams.update({"font.size":10,"axes.unicode_minus":False,"svg.fonttype":"path"})
def rows(file):
    with (path/file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))
summary=rows("summary.csv")
signals={r["channel"]:r for r in rows("signals.csv")}
fig=plt.figure(figsize=(14.5,5.6),facecolor="#fbfcfd")
navy,teal,gray="#203a5d","#008878","#51637a"
fig.text(.05,.90,"PD WRITE    |    远程暂停的生效时间与带宽代价",color=navy,weight="bold",fontsize=19)
fig.text(.05,.835,"两台 H20  ·  单个 P→D 会话  ·  64 KiB / WR  ·  每次写入 128 MiB  ·  2 个数据 QP，共享在途上限",color=gray,fontsize=11)
fig.text(.05,.046,"停流时间按 D 发出 PAUSE 至 P 轮询到最后一个 WRITE CQE 估算，含双机时钟误差。前台 EP 未运行。带宽取暂停前有效载荷。",color=gray)
ax=fig.add_axes([.115,.22,.18,.45],facecolor="none")
ax.set_title("信令往返 P50（μs）",loc="left",pad=20,color=navy,weight="bold")
for i,(key,name) in enumerate([("rdma","RDMA"),("tcp","TCP"),("credit_revoke","Credit 撤销")]):
    x=float(signals[key]["rtt_p50"])
    ax.barh(i,x,height=.49,color=[teal,"#7891ac",navy][i])
    ax.text(x+2,i,f"{x:.1f}",va="center",color=navy)
    ax.text(-3,i,name,ha="right",va="center",color=gray)
ax.set(xlim=(0,110),ylim=(2.55,-.55))
ax.axis("off")
for left,k,title in [(.37,"drain_us95","停流时间 P95（μs）"),(.712,"pre_gbps50","暂停前带宽 P50（Gb/s）")]:
    ax=fig.add_axes([left,.235,.245,.45],facecolor="none")
    ax.set_title(title,loc="left",pad=13,color=navy,weight="bold")
    for medium,label,m,color in [("hbm","HBM → HBM","o",navy),("host","HBM → Host","s",teal)]:
        r=[z for z in summary if z["target"]==medium]
        ax.plot(range(len(r)),[float(z[k]) for z in r],color=color,marker=m,
                ls="--" if medium=="host" else "-",lw=2,ms=6,label=label,
                mfc="white" if medium=="host" else color)
    ax.set(xticks=range(len(r)),xticklabels=[z["wqe"] for z in r],xlabel="在途 WQE 上限")
    ax.set_ylim(bottom=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=gray,length=0,pad=6)
    ax.grid(axis="y",color="#dfe7ed");ax.set_axisbelow(True)
    if left==.37: ax.legend(frameon=False,loc="upper left",fontsize=9)
fig.savefig(path/"pd-write.png",dpi=170)
fig.savefig(path/"pd-write.svg")
