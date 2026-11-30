"""Extract successive Decode iteration start timestamps from one eight-rank r148 trace."""
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


def extract(path):
    metadata=json.loads((path.parent.parent/'profiler_metadata.json').read_bytes())
    ep=next(g for g in metadata['parallel_group_info'].values() if g['group_name']=='ep')
    assert ep['global_ranks']==list(range(8))
    seq=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            kind=r['Type']
            if kind=='_expand_idx_mapping_kernel':
                seq.append(dict(start=int(Decimal(r['Start Time(us)'].strip())*1000),
                                batch=int(r['Input Shapes'].strip('"').split(';')[0]),
                                q=Counter(),post={},prefill=[],rejection=0,draft=0))
            if not seq:continue
            v=seq[-1]
            stream=r['Stream ID']
            if kind=='HcPost':
                v['post'].setdefault(stream,[]).append(int((Decimal(r['Start Time(us)'].strip())+Decimal(r['Duration(us)'].strip()))*1000))
            elif kind=='_prepare_prefill_inputs_kernel':
                v['prefill'].append(int(Decimal(r['Start Time(us)'].strip())*1000))
            elif kind=='QuantBatchMatmulV3' and r['Input Shapes'].strip('"').split(';')[0].endswith(',1280') and r['Output Shapes'].strip('"').split(';')[0].endswith(',32768'):
                v['q'][stream]+=1
            elif kind=='_probabilistic_rejection_kernel':v['rejection']+=1
            elif kind=='_gather_draft_sampled_kernel':v['draft']+=1
    for v in seq:
        streams=[s for s,q in v['q'].items() if 40<=q<=43 and len(v['post'].get(s,[]))>=80]
        v['anchor']=v['post'][streams[0]][79] if len(streams)==1 else None
    return ep['group_rank'],seq


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles',type=Path,nargs='?',default=Path('profiles'))
    parser.add_argument('output',type=Path,nargs='?',default=Path('decode-rounds.json'))
    args=parser.parse_args()
    paths=list(args.profiles.rglob('kernel_details.csv'))
    assert len(paths)==8
    ranks=dict(extract(f) for f in paths)
    assert sorted(ranks)==list(range(8))
    groups=[]
    for i,a in enumerate(ranks[0][:-1]):
        if a['anchor'] is None:continue
        matches=[]
        for rank in range(8):
            hits=[j for j,v in enumerate(ranks[rank][:-1]) if v['anchor'] and abs(v['anchor']-a['anchor'])<1_000_000]
            if len(hits)!=1:break
            matches.append((ranks[rank][hits[0]],ranks[rank][hits[0]+1]))
        if len(matches)!=8:continue
        if any(v['prefill'] or v['rejection']!=1 or not v['draft'] for v,_ in matches):continue
        # Verify that the next marker on every rank also leads to the same collective round.
        anchors=[n['anchor'] for _,n in matches]
        if None in anchors or max(anchors)-min(anchors)>1_000_000:continue
        starts=[v['start'] for v,_ in matches]
        ends=[n['start'] for _,n in matches]
        groups.append(dict(round_rank0=i+1,rank_batch=[v['batch'] for v,_ in matches],
                           global_B=sum(v['batch'] for v,_ in matches),
                           rank_start_ns=starts,rank_next_start_ns=ends,
                           iteration_ms=(max(ends)-max(starts))/1e6))
    print('rank markers',[(i,len(s),sum(v['rejection']>0 for v in s),sum(v['draft']>0 for v in s)) for i,s in sorted(ranks.items())])
    assert groups
    print('rounds',len(groups),'groups',sorted(Counter(v['global_B'] for v in groups).items()),'range ms',min(g['iteration_ms'] for g in groups),max(g['iteration_ms'] for g in groups))
    args.output.write_text(json.dumps(groups,separators=(',',':')),encoding='utf8')

if __name__=='__main__':main()
