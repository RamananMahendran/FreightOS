"""Feasible decoding with cached resource dependencies and adaptive destroy/repair."""
from functools import lru_cache
from random import Random
from time import perf_counter
from Module3.optimizer import FreightHeuristicSolverImproved
from .problem import Plan, compatible, validate

class Decoder:
    def __init__(self,p):
        self.p = p
        self.options = compatible(p)
        self.total = sum(c.priority for c in p.cargos) or 1
        self.priority = sorted(range(len(p.cargos)),key=lambda j:(-p.cargos[j].priority,p.cargos[j].due))
        self.order = sorted(range(len(p.trains)),key=lambda i:p.trains[i].ready)
        self.cached = lru_cache(2048)(self.leg)

    def leg(self,i,group,limits):
        # Key includes every predecessor's resource availability.
        t = self.p.trains[i]
        rows = [self.p.cargos[j] for j in group]
        at = max(t.ready,max(c.release for c in rows))
        times = []
        for limit,(_,duration) in zip(limits,t.route):
            at = max(at,limit)
            times.append(at)
            at += duration
        reward = sum(c.priority*(1-max(0,at-c.due)/48) for c in rows)
        return tuple(times),at,reward

    def build(self,groups,order,pending,mode=0,incremental=True):
        p = self.p
        C,T = p.cargos,p.trains
        loads = [sum(C[j].weight for j in g) for g in groups]
        def choices(j):
            c = C[j]
            return [i for i in self.options[j] if loads[i]+c.weight<=T[i].cap+1e-8]
        if mode==4:
            def regret(j):
                costs = sorted(max(C[j].release,T[i].ready) for i in choices(j))
                return costs[1]-costs[0] if len(costs)>1 else 100
            pending = sorted(pending,key=regret,reverse=True)
        for j in pending:
            opts = choices(j)
            if not opts:
                continue
            c = C[j]
            if mode in (1,5):
                i = min(opts,key=lambda i:T[i].cap-loads[i])
            elif mode in (2,4):
                i = min(opts,key=lambda i:(max(T[i].ready,c.release,
                        max((C[k].release for k in groups[i]),default=0)),-loads[i]))
            else:
                i = opts[0]
            groups[i].append(j)
            loads[i] += c.weight

        if p.policy=='hard':
            # Transfer from donors with surplus, then merge or close partial trains.
            for i in sorted(order,key=lambda i:-loads[i]):
                if not 0<loads[i]<.6*T[i].cap-1e-8:
                    continue
                for k in order:
                    if i==k or T[k].od!=T[i].od or not groups[k]:
                        continue
                    for j in list(groups[k]):
                        w = C[j].weight
                        if (i in self.options[j] and loads[i]+w<=T[i].cap+1e-8 and
                            (loads[k]-w>=.6*T[k].cap or loads[k]<.6*T[k].cap)):
                            groups[k].remove(j)
                            groups[i].append(j)
                            loads[k] -= w
                            loads[i] += w
                        if loads[i]>=.6*T[i].cap-1e-8:
                            break
                    if loads[i]>=.6*T[i].cap-1e-8:
                        break
                if loads[i]<.6*T[i].cap-1e-8:
                    groups[i].clear()
                    loads[i] = 0
        entries = [() for t in T]
        if mode==6:
            order.sort(key=lambda i:max(T[i].ready,max((C[j].release for j in groups[i]),default=0)))
        a = [-1]*len(C)
        free = {}
        cost = .5 if C else 0.
        for i in order:
            if not groups[i]:
                continue
            t = T[i]
            limits = tuple(free.get(s,0) for s,d in t.route)
            times,end,gain = (self.cached if incremental else self.leg)(i,tuple(groups[i]),limits)
            penalty = max(0,.6-loads[i]/t.cap) if p.policy=='soft' else 0
            if end>p.horizon or gain/self.total<penalty:
                continue
            cost += .5*(penalty-gain/self.total)
            entries[i] = times
            for (s,d),x in zip(t.route,times):
                free[s] = x+p.gap
            for j in groups[i]:
                a[j] = i
        return Plan(tuple(a),tuple(entries),cost)

    def greedy(self):
        return self.build([[] for t in self.p.trains],self.order,self.priority)

def legacy_search(decoder,initial,first,seed,deadline,population,generations):
    """Rev 5 evolution with a matched decoder and full rescoring of sequence moves."""
    p = decoder.p
    best = initial
    class Matched(FreightHeuristicSolverImproved):
        def fitness_function(self,solution,use_cache=True):
            nonlocal best
            if perf_counter()>=deadline:
                raise TimeoutError
            groups = [[] for t in p.trains]
            for j,i in solution['allocation'].items():
                if i is not None and i in decoder.options[j]:
                    groups[i].append(j)
            plan = decoder.build(groups,solution['train_sequence'],[],incremental=False)
            if plan.objective<best.objective:
                best = plan
            solution['_fitness'] = plan.objective
            return plan.objective

        def opt_local_search(self,solution):
            self.fitness_function(solution)
            for _ in range(4):
                if len(p.trains)<2:
                    break
                trial = self._clone_solution(solution)
                seq = trial['train_sequence']
                i,j = self.rng.sample(range(len(seq)),2)
                seq[i],seq[j] = seq[j],seq[i]
                if self.fitness_function(trial)<solution['_fitness']:
                    solution = trial
            return solution

    trains = [dict(id=i,origin=t.od,destination=t.od,priority=1,max_capacity_tons=t.cap,
                   ready_time_hrs=t.ready) for i,t in enumerate(p.trains)]
    cargos = [dict(id=j,origin=c.od,destination=c.od,weight=c.weight,priority=c.priority,
                   due_date_offset_hrs=c.due) for j,c in enumerate(p.cargos)]
    solver = Matched(trains,cargos,[],seed=seed,population_size=population,max_iterations=generations)
    try:
        solver.solve()
    except TimeoutError:
        pass
    return best,dict(first=first,status='feasible',fallback=not any(best.entries))

def solve(p,variant,seed,deadline,population=40,generations=250):
    rng = Random(seed)
    decoder = Decoder(p)
    C,T = p.cargos,p.trains
    initial = decoder.greedy()
    validate(p,initial)
    first = perf_counter()
    best = initial
    pop = [(initial,decoder.order)]
    legacy = variant=='B2'
    if legacy and T and C and first<deadline:
        return legacy_search(decoder,initial,first,seed,deadline,population,generations)
    joint = variant in ('M2','M3')
    ox = FreightHeuristicSolverImproved([],[],[],seed=seed)
    weights = [[1.]*5,[1.]*4]
    credit = [[0.]*5,[0.]*4]
    stale = gen = 0
    def accept(plan,order):
        nonlocal best
        if plan.objective<best.objective:
            best = plan
        if not any(plan==old for old,_ in pop):
            pop.append((plan,order))
    if variant!='B0' and best.objective>1e-9 and T:
        for n in range(1,population):
            if perf_counter()>=deadline:
                break
            mode = 0 if legacy else n%4
            jobs = decoder.priority.copy()
            order = decoder.order.copy()
            rng.shuffle(order)
            if mode==1:
                jobs.sort(key=lambda j:-C[j].weight)
            elif mode==2:
                jobs.sort(key=lambda j:C[j].due)
            elif mode==3:
                for start in range(0,len(jobs),8):
                    block = jobs[start:start+8]
                    rng.shuffle(block)
                    jobs[start:start+8] = block
            if joint and n%4==2:
                # Pack releases in chronological order onto the earliest available rake.
                jobs.sort(key=lambda j:C[j].release+rng.uniform(-.05,.05)*n)
                mode = 6
            accept(decoder.build([[] for t in T],order,jobs,mode,joint),order)
        for gen in range(1,generations+1):
            if stale>=20 or best.objective<=1e-9 or perf_counter()>=deadline:
                break
            before = best.objective
            parents = sorted(pop,key=lambda pair:pair[0].objective)
            pop = parents[:4]
            def tournament():
                return min(rng.choices(parents,k=4),key=lambda pair:pair[0].objective)
            for b in range(population-4):
                if perf_counter()>=deadline:
                    break
                a,order = tournament()
                other,seq = tournament()
                if joint and b%3==1:
                    # Preserve an elite packing and explore a route-compatible swap.
                    elite,sequence = parents[0]
                    bins = [[] for t in T]
                    for j,i in enumerate(elite.allocation):
                        if i>=0:
                            bins[i].append(j)
                    j = rng.randrange(len(C))
                    i = elite.allocation[j]
                    alternatives = [k for k in decoder.options[j] if k!=i and bins[k]]
                    if alternatives:
                        k = rng.choice(alternatives)
                        h = rng.choice(bins[k])
                        jobs = [j,h]
                        bins[k].remove(h)
                        if i>=0:
                            bins[i].remove(j)
                        if sum(C[q].weight for q in bins[k])+C[j].weight<=T[k].cap:
                            bins[k].append(j)
                            jobs.remove(j)
                        if i>=0 and i in decoder.options[h] and sum(C[q].weight for q in bins[i])+C[h].weight<=T[i].cap:
                            bins[i].append(h)
                            jobs.remove(h)
                        accept(decoder.build(bins,sequence.copy(),jobs,0),sequence)
                    continue
                alns = variant=='M3' and b<3 and (gen%5==0 or stale>=8)
                if alns:
                    a,order = parents[0]
                order = ox._order_crossover({'train_sequence':order},{'train_sequence':seq})
                left = rng.randrange(len(order))
                block = order[left:left+rng.randint(1,3)]
                del order[left:left+len(block)]
                pos = rng.randrange(len(order)+1)
                order[pos:pos] = block
                groups = [[] for t in T]
                selected = set(rng.sample(order,len(T)//2)) if joint and not alns else set()
                pending = []
                mode = 0
                if alns:
                    remove,insert = [rng.choices(range(len(w)),weights=w)[0] for w in weights]
                    mode = [2,4,0,5][insert]
                    load = [0.]*len(T)
                    for j,i in enumerate(a.allocation):
                        if i>=0:
                            load[i] += C[j].weight
                    anchor = rng.choice(C)
                    def rank(j):
                        i = a.allocation[j]
                        if i<0:
                            return 1e6
                        arrival = a.entries[i][-1]+T[i].route[-1][1]
                        return (rng.random(),C[j].due-arrival,load[i]/T[i].cap,
                                T[i].ready-a.entries[i][0],100*(C[j].od!=anchor.od)+abs(C[j].due-anchor.due))[remove]
                    destroy = set(sorted(range(len(C)),key=rank)[:max(1,int(len(C)*rng.uniform(.1,.25)))])
                for j in decoder.priority:
                    i = a.allocation[j]
                    if other.allocation[j] in selected:
                        i = other.allocation[j]
                    elif i in selected:
                        i = -1
                    if i<0 or (j in destroy if alns else rng.random()<min(.4,.15+.015*stale)):
                        pending.append(j)
                    else:
                        groups[i].append(j)
                if not alns and pending:
                    rng.shuffle(pending)
                    if joint:
                        mode = rng.choice([1,2,5])
                        j = pending[0]
                        opts = decoder.options[j]
                        if opts:
                            group = groups[rng.choice(opts)]
                            if group:
                                pending.append(group.pop(rng.randrange(len(group))))
                        pending.sort(key=lambda j:-C[j].priority)
                if joint and not alns and b%2:
                    mode = 6
                    pending.sort(key=lambda j:C[j].release)
                child = decoder.build(groups,order,pending,mode,joint)
                accept(child,order)
                if alns and child.objective<a.objective:
                    credit[0][remove] += 1
                    credit[1][insert] += 1
            if gen%10==0:
                for w,s in zip(weights,credit):
                    for k in range(len(w)):
                        w[k] = .8*w[k]+.2*(1+s[k])
                        s[k] = 0
            stale = stale+1 if best.objective>=before-1e-10 else 0
    return best,dict(first=first,generations=gen,cache_hits=decoder.cached.cache_info().hits,
                     fallback=not any(best.entries),status='feasible')
