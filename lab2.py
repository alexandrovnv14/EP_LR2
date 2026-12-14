import argparse, csv, json, random, statistics, time
from pathlib import Path

N=30; POP=60; BUDGET=6000; ELITE=2; CROSS=.9; PM=1/N
DATA=Path(__file__).parent/'features.json'

def generate():
    r=random.Random(2026); items=[]
    for i in range(N):
        deps=[] if i<5 else sorted(r.sample(range(i),r.choice([0,0,1,1,2])))
        items.append({'id':i+1,'name':f'Функция {i+1:02}','value':r.randint(10,100),'cost':r.randint(4,20),'time':r.randint(2,12),'requires':[j+1 for j in deps]})
    return {'seed':2026,'budget':150,'time_limit':90,'features':items}

def metrics(bits,data):
    f=data['features']; value=sum(a['value']*b for a,b in zip(f,bits)); cost=sum(a['cost']*b for a,b in zip(f,bits)); days=sum(a['time']*b for a,b in zip(f,bits))
    missing=sum(1 for i,a in enumerate(f) if bits[i] for j in a['requires'] if not bits[j-1])
    return value,cost,days,missing

def feasible(bits,data):
    _,c,t,m=metrics(bits,data); return c<=data['budget'] and t<=data['time_limit'] and m==0

def repair(bits,data):
    bits=bits[:]; features=data['features']
    # Remove features whose prerequisites are absent, including cascading dependents.
    def prune():
        changed=True
        while changed:
            changed=False
            for i,a in enumerate(features):
                if bits[i] and any(not bits[j-1] for j in a['requires']): bits[i]=0; changed=True
    prune()
    while True:
        _,c,t,_=metrics(bits,data)
        if c<=data['budget'] and t<=data['time_limit']: break
        # Remove a low value-to-normalized-resource feature and cascade dependents.
        k=min((i for i,b in enumerate(bits) if b),key=lambda i:features[i]['value']/(features[i]['cost']/data['budget']+features[i]['time']/data['time_limit']))
        bits[k]=0; prune()
    return bits

def score(bits,data,method):
    v,c,t,m=metrics(bits,data)
    # One unit of resource violation costs 20; missing dependency costs 200.
    return v-20*max(0,c-data['budget'])-20*max(0,t-data['time_limit'])-200*m if method=='penalty' else v

def run(seed,data,method,operator):
    rng=random.Random(seed); pop=[[rng.randrange(2) for _ in range(N)] for _ in range(POP)]
    if method=='repair': pop=[repair(x,data) for x in pop]
    evaluations=0; best=None; bestval=-1; valid_count=0; trace=[]
    def evaluate(x):
        nonlocal evaluations,best,bestval,valid_count
        evaluations+=1; v=metrics(x,data)[0]
        if feasible(x,data):
            valid_count+=1
            if v>bestval: bestval=v; best=x[:]
        return score(x,data,method)
    vals=[evaluate(x) for x in pop]; trace.append((evaluations,bestval))
    while evaluations<BUDGET:
        order=sorted(range(POP),key=vals.__getitem__,reverse=True); new=[pop[i][:] for i in order[:ELITE]]; nv=[vals[i] for i in order[:ELITE]]
        for _ in range(min(POP-ELITE,BUDGET-evaluations)):
            def select(): return max((rng.randrange(POP) for _ in range(3)),key=vals.__getitem__)
            a,b=pop[select()],pop[select()]
            if rng.random()<CROSS:
                if operator=='onepoint':
                    k=rng.randrange(1,N); child=a[:k]+b[k:]
                else: child=[a[i] if rng.randrange(2) else b[i] for i in range(N)]
            else: child=a[:]
            child=[v^(rng.random()<PM) for v in child]
            if method=='repair': child=repair(child,data)
            new.append(child); nv.append(evaluate(child))
        pop,vals=new,nv; trace.append((evaluations,bestval))
    return bestval,best,valid_count,trace

def baseline(seed,data):
    rng=random.Random(seed); best=-1; bestx=None
    # Construct feasible candidates in random order; accept a feature only if all constraints remain satisfied.
    for _ in range(BUDGET):
        bits=[0]*N; order=list(range(N)); rng.shuffle(order)
        for i in order:
            trial=bits[:]; trial[i]=1
            if feasible(trial,data): bits=trial
        v=metrics(bits,data)[0]
        if v>best: best=v; bestx=bits
    return best,bestx

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=20); p.add_argument('--seed-start',type=int,default=1); p.add_argument('--out',default='results'); args=p.parse_args()
    if args.runs<1: p.error('runs must be positive')
    data=json.loads(DATA.read_text(encoding='utf-8')); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; curves=[]
    for method in ('repair','penalty'):
        for op in ('onepoint','uniform'):
            name=method+'_'+op
            for seed in range(args.seed_start,args.seed_start+args.runs):
                start=time.perf_counter(); val,bits,valid,trace=run(seed,data,method,op); seconds=time.perf_counter()-start
                rows.append([name,seed,val,valid/BUDGET,seconds,'' if bits is None else ''.join(map(str,map(int,bits)))])
                curves.extend([[name,seed,i,n,v] for i,(n,v) in enumerate(trace)])
    for seed in range(args.seed_start,args.seed_start+args.runs):
        start=time.perf_counter(); val,bits=baseline(seed,data); rows.append(['baseline',seed,val,1,time.perf_counter()-start,''.join(map(str,bits))])
    for name,head,data_rows in [('runs.csv',['method','seed','best_value','feasible_fraction','seconds','bits'],rows),('trajectories.csv',['method','seed','generation','evaluations','best_feasible_value'],curves)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(head); w.writerows(data_rows)
    summary={}
    for name in sorted(set(r[0] for r in rows)):
        rs=[r for r in rows if r[0]==name]; vs=[r[2] for r in rs if r[2]>=0]
        summary[name]={'best':max(vs) if vs else None,'mean':statistics.mean(vs) if vs else None,'median':statistics.median(vs) if vs else None,'std_sample':statistics.stdev(vs) if len(vs)>1 else 0,'worst':min(vs) if vs else None,'success_runs':len(vs),'mean_feasible_fraction':statistics.mean(r[3] for r in rs),'best_seed':max(rs,key=lambda r:r[2])[1]}
    best=max(rows,key=lambda r:r[2]); bits=[int(c) for c in best[5]]
    result={'method':best[0],'seed':best[1],'value_cost_time_missing':metrics(bits,data),'features':[a for a,b in zip(data['features'],bits) if b]}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); (out/'best_solution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
