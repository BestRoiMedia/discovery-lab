"""CPU search for neighboring resonator settings. Use 'python discover.py --help'."""
from __future__ import annotations
import os
# Tiny dense systems, one process. Do not modify persistent system settings.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import sqlite3
import statistics
import sys
import time

import numpy as np
from physics import Grid, verify_reference

HERE = Path(__file__).resolve().parent
CONF = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
FLOOR, TARGET = CONF["transmission_floor"], CONF["routing_floor"]
BATCH = CONF["batch_pairs"]
METHODS = CONF["methods"]
SIZE = CONF["side"]**2
if (CONF["side"], CONF["link"], CONF["detuning"], CONF["loss"]) != (5,.55,.55,.035):
    raise ValueError("The study requires the frozen 5x5 grid and original parameters.")

def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(data, encoding="utf-8", newline="")
    temp.replace(path)

def bits(word):
    return format(word, f"0{SIZE}b")

@dataclass(frozen=True)
class Observation:
    word: int
    a: float      # total transmitted with A
    b: float      # total transmitted with B
    x: float      # Y1 fraction of transmitted A
    y: float      # Y1 fraction of transmitted B

    def cell(self):
        return 10 * min(9,int(10*self.y)) + min(9,int(10*self.x))

    def score(self):
        return min(self.a,self.b)

def measure(grid,words):
    amp = grid.solve(words)
    p = np.abs(amp)**2
    totals = p.sum(axis=1)
    if not np.all(np.isfinite(totals)) or np.min(totals)<1e-12:
        raise ArithmeticError("A dark or non-finite response needs a separate bin.")
    fractions = p[:,0,:]/totals
    for k, t, f, z in zip(words,totals,fractions,amp):
        yield Observation(int(k),float(t[0]),float(t[1]),float(f[0]),float(f[1])), z.astype("<c16").tobytes()

class Search:
    """Log every observation. The archive controls proposals, never erases history."""
    def __init__(self,seed,method):
        self.seed,self.method = seed,method
        self.rng = random.Random(seed)
        self.seen,self.archive = {},{}
        self.actions = [0]*SIZE
        self.reward = [0.]*SIZE
        self.hits,self.first,self.best,self.checked = 0,None,None,0

    def observe(self,o):
        if o.word in self.seen:
            raise RuntimeError("Duplicate state in one trial")
        for i in range(SIZE):
            old = self.seen.get(o.word ^ (1<<i))
            if old is None:
                continue
            self.checked+=1
            if min(old.a,o.a) < FLOOR:
                continue
            high,low = (old,o) if old.x>=o.x else (o,old)
            quality = min(high.x,1-low.x)
            if self.best is None or quality > self.best[0]+1e-12:
                self.best = quality, high, low
            if quality>=TARGET:
                self.hits+=1
                if self.first is None:
                    self.first = len(self.seen)+1  # logical index within batched measurements
        self.seen[o.word]=o
        cell=o.cell()
        prior=self.archive.get(cell)
        if prior is None or o.score() > prior.score()+1e-12:
            self.archive[cell]=o

    def pair(self,u,v):
        delta=u.word^v.word
        if delta.bit_count()!=1:
            raise RuntimeError("Invalid probe pair")
        bit=delta.bit_length()-1
        # Online reward from the deliberately probed edge, available to every arm.
        reward=abs(u.x-v.x)*min(1., min(u.a,v.a)/FLOOR)
        self.actions[bit]+=1
        self.reward[bit]+=reward
        self.observe(u)
        self.observe(v)

    def propose(self):
        rng=self.rng
        cold = len(self.seen)<2*CONF["warmup_pairs"]
        guided = self.method!="random" and not cold
        learned = self.method=="learn" and not cold
        parents=list(self.archive.values())
        reserved=set()
        proposed=[]
        count=CONF["prior_count"]
        estimates=[(r+count*CONF["prior_reward"])/(n+count) for n,r in zip(self.actions,self.reward)]
        for _ in range(BATCH):
            for attempt in range(1000):
                if guided and rng.random()>=CONF["random_anchor_rate"] and attempt<50:
                    k=rng.choice(parents).word
                    for i in rng.sample(range(SIZE),rng.choice((1,1,1,2,2,3))):
                        k ^= 1<<i
                else:
                    k=rng.randrange(1<<SIZE)
                if k in self.seen or k in reserved:
                    continue
                flip=rng.randrange(SIZE)
                if learned and rng.random()>=CONF["random_learned_flip_rate"] and attempt<50:
                    # Rotating the tiebreak avoids favoring low-index bits.
                    flip=max(((flip+i)%SIZE for i in range(SIZE)),key=estimates.__getitem__)
                m=k^(1<<flip)
                if m in self.seen or m in reserved:
                    continue
                reserved.update((k,m))
                proposed.extend((k,m))
                break
            else:
                raise RuntimeError("Could not sample a fresh pair.")
        return proposed

    def summary(self):
        row=dict(method=self.method,seed=self.seed,patterns=len(self.seen),bins=len(self.archive),
                 edges_checked=self.checked,qualified_pairs=self.hits,first_hit_index=self.first,
                 best_routing=None,Y1_state=None,Y2_state=None,Y1_state_throughput=None,
                 Y2_state_throughput=None,flip_from_left=None)
        if self.best:
            quality,one,two=self.best
            row.update(best_routing=quality,Y1_state=bits(one.word),Y2_state=bits(two.word),
                       Y1_state_throughput=one.a,Y2_state_throughput=two.a,
                       flip_from_left=SIZE+1-(one.word^two.word).bit_length())
        return row

def open_log(folder,spec):
    folder.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(folder/"history.sqlite3",timeout=5)
    db.executescript("""
      CREATE TABLE IF NOT EXISTS metadata (tag TEXT PRIMARY KEY, data TEXT);
      CREATE TABLE IF NOT EXISTS log (
        seed INTEGER, method TEXT, idx INTEGER, word INTEGER,
        transmission_a REAL, transmission_b REAL, share_a1 REAL, share_b1 REAL,
        amplitude BLOB, PRIMARY KEY (seed,method,idx), UNIQUE(seed,method,word));
    """)
    signature=json.dumps(spec,sort_keys=True)
    old=db.execute("SELECT data FROM metadata WHERE tag='spec'").fetchone()
    if old and old[0]!=signature:
        db.close()
        raise ValueError("Run metadata differs. Choose a fresh --out directory.")
    if not old:
        with db:
            db.execute("INSERT INTO metadata VALUES ('spec',?)",(signature,))
    atomic(folder/"settings.json",json.dumps(spec,indent=2)+"\n")
    return db

def trial(db,grid,seed,method,budget,limit=None):
    """Replay completed batches to restore RNG, archive, edge counts, and rewards."""
    s=Search(seed,method)
    hist=db.execute("""SELECT word,transmission_a,transmission_b,share_a1,share_b1
         FROM log WHERE seed=? AND method=? ORDER BY idx""",(seed,method)).fetchall()
    if len(hist)%(2*BATCH) or len(hist)>budget:
        raise RuntimeError("Invalid checkpoint length")
    for i in range(0,len(hist),2*BATCH):
        batch=hist[i:i+2*BATCH]
        if s.propose()!=[r[0] for r in batch]:
            raise RuntimeError("Replay differed. Preserve the old folder and start a new one.")
        for j in range(0,len(batch),2):
            s.pair(Observation(*batch[j]),Observation(*batch[j+1]))
    count=0
    while len(s.seen)<budget and (limit is None or count<limit):
        before=len(s.seen)
        batch=list(measure(grid,s.propose()))
        for j in range(0,len(batch),2):
            s.pair(batch[j][0],batch[j+1][0])
        with db:
            db.executemany("INSERT INTO log VALUES(?,?,?,?,?,?,?,?,?)",
                 [(seed,method,before+i+1,o.word,o.a,o.b,o.x,o.y,z)
                  for i,(o,z) in enumerate(batch)])
        count+=1
    return s.summary(), len(s.seen)-len(hist)

def summarize(rows):
    report={}
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        strongest=max(group,key=lambda r:r['best_routing'] or 0.)
        values=[r["best_routing"] or 0. for r in group]
        report[method]=dict(runs=len(group),successful_runs=sum(r["qualified_pairs"]>0 for r in group),
            total_qualifying_pairs=sum(r["qualified_pairs"] for r in group),
            median_qualifying_pairs=statistics.median(r["qualified_pairs"] for r in group),
            median_best_routing=statistics.median(values),best_example=strongest)
    return report

def run(args):
    if args.mode=="verify":
        print(json.dumps(verify_reference(),indent=2))
        return
    grid=Grid(CONF["side"])
    # Warm up BLAS and check the example before timing. No reference lookup in searches.
    list(measure(grid,[0,1]))
    budget=CONF["words_per_method_per_seed"]
    seeds=1 if args.mode=="bench" else CONF["seeds"]
    start=args.start if args.start is not None else CONF["seed_start"]
    folder=args.out or Path("runs")/(args.mode+"-"+str(start))
    fingerprint=hashlib.sha256(b"".join((HERE/f).read_bytes().replace(b"\r\n",b"\n")
                              for f in ("discover.py","physics.py","protocol.json"))).hexdigest()
    spec=dict(protocol=CONF,mode=args.mode,first_seed=start,trials=seeds,code=fingerprint,
              os=platform.system(),cpu_arch=platform.machine(),python=platform.python_version(),
              numpy=np.__version__,sqlite=sqlite3.sqlite_version)
    db=open_log(folder,spec)
    rows=[]
    done=0
    try:
        t0=time.perf_counter()
        for seed in range(start,start+seeds):
            for method in METHODS:
                row,n=trial(db,grid,seed,method,budget)
                rows.append(row)
                done+=n
                print(f"{seed}  {method:6s}   {row['qualified_pairs']:3} qualifying pairs   "
                      f"best routing {100*(row['best_routing'] or 0):6.2f}%    {n} new patterns",flush=True)
        seconds=time.perf_counter()-t0
        summary=summarize(rows)
        table=io.StringIO()
        writer=csv.DictWriter(table,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic(folder/"trials.csv",table.getvalue())
        atomic(folder/"results.json",json.dumps(summary,indent=2)+"\n")
        fresh=(done==seeds*len(METHODS)*budget)
        for arm,r in summary.items():
            print(f"{arm:6s}  {r['successful_runs']}/{seeds} successful runs, median {r['median_qualifying_pairs']} qualifying pairs")
        if fresh:
            timing=dict(fresh=True,seconds=seconds,evaluations=done,evaluations_per_second=done/seconds,
                        utc=datetime.now(timezone.utc).isoformat())
            atomic(folder/"timing.json",json.dumps(timing,indent=2)+"\n")
            print(f"Fresh timed run: {done:,} evaluations in {seconds:.2f} s, {done/seconds:,.0f} evaluations/s.")
        else:
            print("Resumed or replayed. Use a fresh --out directory to measure speed.")
        print("Results:",folder.resolve())
    finally:
        db.close()

if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("mode",nargs="?",choices=("bench","pilot","verify"),default="bench",
                     help="One 5x5 seed for timing, twelve for the pilot, or the 4x4 reference")
    arg.add_argument("--out",type=Path,help="Destination or existing folder to resume")
    arg.add_argument("--start",type=int,help="First seed. Default 1000")
    try:
        run(arg.parse_args())
    except KeyboardInterrupt:
        sys.exit("Paused. Repeat the same command to replay saved batches and continue.")
