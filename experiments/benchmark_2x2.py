import json, os, statistics, time, sys
sys.path.insert(0,'.')
import main
from pathlib import Path
queries=json.load(open('queries_all24.json'))[:8]
out={}
for threads in (2,4):
    os.environ['AI2SEE_THREADS']=str(threads)
    backend=main.make_backend('clip')
    for cache in (True,False):
        main.clear_search_caches(); times=[]
        for q in queries:
            if not cache: main.clear_search_caches()
            t=time.perf_counter()
            main.search_index(Path('index'),[q],backend,temporal_mode='order',transition_mode='auto',rejection_mode='auto')
            times.append(round(time.perf_counter()-t,3))
        out[f'threads{threads}_cache{"on" if cache else "off"}']={'per_query_s':times,'median_s':round(statistics.median(times),3),'total_s':round(sum(times),3)}
        print(out)
json.dump(out,open('experiments/stage4_benchmark_2x2.json','w'),indent=1)
