"""Verify each window and compute per-sample timing using paired raw clocks."""
from pathlib import Path
from collections import defaultdict, Counter
import sys, csv, json, math, lzma, statistics

def check(ok,msg):
    if not ok: raise ValueError(msg)

def q(values,p):
    xs=sorted(values)
    x=(len(xs)-1)*p
    i=int(x)
    return xs[i]+(x-i)*(xs[min(len(xs)-1,i+1)]-xs[i])

def analyze(row):
    p,d=row["p"],row["d"]
    pc,dc=row["cal_p"],row["cal_d"]
    probes=[]
    for i in range(0,len(pc),2):
        # Offset O=P-D. Non-negative wire time => P(tx)-D(rx) <= O <= P(rx)-D(tx).
        probes.append((pc[i+1]-dc[i+1],pc[i]-dc[i]))
    low=max(x for x,y in probes)
    high=min(y for x,y in probes)
    check(high>=low,"empty clock interval")
    offset=(low+high)//2
    # D sends PAUSE after READY. Both P's observer and its gate see this word.
    lo=max(d[0]+low,p[2])
    hi=min(d[0]+high,p[3],p[6])
    check(lo<=hi,"sample violates clock bounds")
    t=(lo+hi)//2
    check(row["ok"] and p[13]==p[14]==row["bytes"]//65536 and not any(p[17:]),"integrity")
    check(0<p[15]<=row["cap"] and p[4]<=row["cap"],"outstanding")
    check(0<p[1]<=p[9]==p[10]<p[13] and p[11]==0,"pending or drain count")
    check(p[5]>=max(p[6],p[8]) and p[12]-max(p[7],p[8])>100000,"not quiet")
    check(d[2]>=d[1]>=d[0] and p[16]>=p[5],"resume")
    return dict(kind=row["kind"],cap=row["cap"],block=row["block"],index=row["index"],
        pre_gbps=p[1]*65536*8/(p[2]-p[0]),peak=p[15],visible_out=p[4],
        sync_half_us=(high-low)/2000,visible_us=(min(p[3],p[6])-t)/1000,
        gate_us=(p[6]-t)/1000,post_late_us=(p[7]-t)/1000,
        active=int(p[8]>t),definite_active=int(p[8]>hi),
        local_gate_to_completion_us=max(0,p[8]-p[6])/1000,
        local_visible_to_completion_us=max(0,p[8]-min(p[3],p[6]))/1000,
        drain_lo_us=max(0,p[8]-hi)/1000,
        drain_us=max(0,p[8]-t)/1000,drain_hi_us=max(0,p[8]-lo)/1000,
        drain_ack_us=(d[2]-d[0])/1000,resume_us=(p[16]-d[3]-offset)/1000,
        pending=p[13]-p[9],quiet_us=(p[12]-p[8])/1000)

def table(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(path):
    read=lzma.open if path.suffix==".xz" else open
    samples=[]
    missed=[]
    with read(path,"rt") as f:
        signals=json.loads(next(f))["rtt_ns"]
        for line in f:
            record=json.loads(line)
            p=record["p"]
            if p[6]==0 and p[9]==p[10]==p[13]==p[14]==record["bytes"]//65536:
                check(not any(p[17:]) and record["ok"], "missed transfer error")
                missed.append(dict(kind=record["kind"],cap=record["cap"],index=record["index"]))
                continue
            samples.append(analyze(record))
    dest=path.parent/path.name.split("-p.jsonl")[0]
    dest.mkdir(exist_ok=True)
    (dest/"missed.json").write_text(json.dumps(missed,indent=2)+"\n")
    print(len(samples),"completed windows;",len(missed),"missed")
    sig=[]
    for name,values in signals.items():
        us=[x/1000 for x in values]
        sig.append(dict(channel=name,n=len(us),rtt_p50=q(us,.5),rtt_p95=q(us,.95),
                        rtt_p99=q(us,.99),half_rtt_p50=q(us,.5)/2))
    table(dest/"signals.csv",sig)
    for s in sig: print(s)
    if not samples:return
    table(dest/"samples.csv",samples)
    by=defaultdict(list)
    for r in samples:by[(r["kind"],r["cap"])].append(r)
    rows=[]
    for (kind,cap),all_samples in sorted(by.items()):
        active=[r for r in all_samples if r["active"]]
        row=dict(target=kind,wqe=cap,n=len(all_samples),active=len(active),
                 definite_active=sum(r["definite_active"] for r in all_samples))
        for key in ("pre_gbps","peak","visible_out","sync_half_us","visible_us","gate_us",
                    "local_gate_to_completion_us","local_visible_to_completion_us",
                    "drain_us","drain_lo_us","drain_hi_us","drain_ack_us","resume_us"):
            for p in (50,95,99):
                row[key+str(p)]=round(q([r[key] for r in active],p/100),4)
        rows.append(row)
        print(kind,cap,len(active),*[row[k] for k in
             ("pre_gbps50","visible_out50","visible_us50","gate_us50","drain_us50",
              "drain_us95","drain_us99","drain_ack_us50","sync_half_us95")])
    table(dest/"summary.csv",rows)

if __name__=="__main__":
    main(Path(sys.argv[1]))
