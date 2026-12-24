import pandas as pd
import pytest
from Module3.benchmarks.statistics import interval,bootstrap,paired
from Module3.benchmarks.generate_instances import generate,CFG

def test_matrix():
    src = {str(i):[dict(weight=5,priority=.8)] for i in range(8)}
    paths = {k:((k,2.),) for k in src}
    for size in CFG['sizes']:
        p = generate(src,paths,size,125,'congested',1000)
        assert len(p.cargos)==size[1]
        for od in {t.od for t in p.trains}:
            assert sum(c.weight for c in p.cargos if c.od==od)==pytest.approx(
                1.25*sum(t.cap for t in p.trains if t.od==od))
        assert p==generate(src,paths,size,125,'congested',1000)

def test_censoring_and_ties():
    rows = []
    for variant,seeds in [('B1',range(3)),('M3',range(2000,2010))]:
        for s in seeds:
            for b in [.1,1,5]:
                rows.append(dict(variant=variant,seed=s,budget=b,valid=True,overrun=False,
                                 objective=.2 if variant=='M3' or b==5 else .5,fallback=False))
    df = pd.DataFrame(rows+[dict(variant='B1',seed=99,budget=60,valid=True,overrun=False,
                                 objective=.2,proven=True,bound=.2,fallback=False)])
    assert paired(df)['conservative']==10
    assert interval(df,.01)[1]==float('inf')
    df.loc[df.seed==99,'objective'] = .3
    with pytest.raises(ValueError):
        paired(df)
    group = pd.DataFrame([dict(fleet=20,ratio=100,traffic='normal',speed=3)]*7)
    assert bootstrap(group,'speed')==pytest.approx([3]*3)
