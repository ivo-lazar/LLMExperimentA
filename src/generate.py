"""Generate a reproducible miniature-world corpus, using only Python stdlib."""
import argparse, json, random, re
from pathlib import Path

PEOPLE = 'anna ben clara david emma finn grace henry iris jack'.split()
OBJECTS = 'ball cup book toy key spoon apple pencil stone bottle coin brush sock hat block plate ring shell'.split()
COLORS = 'red blue green yellow white black orange purple'.split()
PLACES = 'box bag basket drawer cupboard room'.split()
SURFACES = 'table chair shelf desk bench'.split()
PROPS = {'color': COLORS, 'weight': ['heavy','light'], 'size': ['large','small']}
TOKEN = re.compile(r"[a-z]+|[^\w\s]", re.I)
STAGES = ['properties','spatial','comparison','movement']

def tokens(s): return TOKEN.findall(s.lower())

def world(r, stage):
    p,q = r.sample(PEOPLE,2)
    a,b,c = r.sample(OBJECTS,3)
    x,y = r.sample(PLACES,2)
    u,v = r.sample(SURFACES,2)
    color,other = r.sample(COLORS,2)
    if stage == 'properties':
        prop = r.choice(['heavy','light','large','small'])
        return r.choice([
            f'{p} has a {a}. the {a} is {color}. {q} has a {b}. the {b} is {other}.',
            f'the {a} is {color}. the {b} is {other}. the {a} is {prop}. {p} takes the {a}.',
            f'{p} owns the {color} {a}. {q} owns the {other} {b}. the {a} belongs to {p}. the {b} belongs to {q}.' ])
    if stage == 'spatial':
        return r.choice([
            f'the {color} {a} is above the {b}. the {b} is below the {a}. the {c} is on the {u}.',
            f'the {a} is below the {b}. the {b} is above the {a}. the {other} {c} is beside the {v}.',
            f'the {a} is beside the {b}. the {b} is beside the {a}. the {c} is in the {x}.',
            f'the {a} is in the {x}. the {x} is on the {u}. the {b} is in the {y}. the {y} is on the {v}.' ])
    if stage == 'comparison':
        rel,inv = r.choice([('larger','smaller'),('smaller','larger'),('heavier','lighter'),('lighter','heavier')])
        return r.choice([
            f'the {a} is {rel} than the {b}. the {b} is {inv} than the {a}. the {c} is {color}.',
            f'the {a} is {rel} than the {b}. the {b} is {rel} than the {c}. therefore the {a} is {rel} than the {c}.',
            f'the {b} is {rel} than the {c}. the {a} is {rel} than the {b}. therefore the {c} is {inv} than the {a}.' ])
    return r.choice([
        f'the {a} is in the {x}. {p} takes the {a} out of the {x}. {p} puts the {a} in the {y}. now the {a} is in the {y}.',
        f'the {a} is in the {x}. the {b} is in the {y}. {p} takes the {a} out of the {x}. {p} puts the {a} in the {y}. the {b} is still in the {y}.',
        f'the {a} is in the {x}. {p} moves the {x} from the {u} to the {v}. the {a} is still in the {x}.',
        f'the {a} is on the {u}. {p} takes the {a} from the {u}. {p} puts the {a} on the {v}. now the {a} is on the {v}.' ])

def probes(r, n=200):
    rows=[]
    def add(task, prompt, answer, choices, pair):
        rows.append(dict(task=task,prompt=prompt,answer=answer,choices=choices,pair_id=pair))
    for i in range(n):
        a,b,c,d=r.sample(OBJECTS,4); p,q=r.sample(PEOPLE,2); x,y,z=r.sample(PLACES,3); u,v=r.sample(SURFACES,2)
        color,other=r.sample(COLORS,2)
        # Counterfactual pairs: same query and candidates; change the premises.
        for k in range(2):
            co,alt=(color,other) if k==0 else (other,color)
            add('property_binding',f'the {a} is {co}. the {b} is {alt}. the {a} is [MASK].',co,[color,other],f'property-{i}')
            rel,inv=('above','below') if k==0 else ('below','above')
            add('spatial_inverse',f'the {a} is {rel} the {b}. the {b} is [MASK] the {a}.',inv,['above','below'],f'spatial-{i}')
            rel,inv=('larger','smaller') if k==0 else ('smaller','larger')
            add('comparison_three_hops',f'the {b} is {rel} than the {c}. the {c} is {rel} than the {d}. the {a} is {rel} than the {b}. therefore the {d} is [MASK] than the {a}.',inv,['larger','smaller'],f'chain-{i}')
            dest, distract=(y,z) if k==0 else (z,y)
            add('movement_two_steps',f'the {a} is in the {x}. {p} takes the {a} out of the {x}. {p} puts the {a} in the {distract}. {q} takes the {a} out of the {distract}. {q} puts the {a} in the {dest}. now the {a} is in the [MASK].',dest,[y,z],f'move-{i}')
            add('object_persistence',f'the {a} is in the {dest}. the {b} is in the {distract}. {p} moves the {dest} from the {u} to the {v}. the {a} is still in the [MASK].',dest,[y,z],f'persistence-{i}')
    for row in rows: r.shuffle(row['choices'])
    r.shuffle(rows)
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--tokens',type=int,default=1_000_000); ap.add_argument('--out', type=Path, default=Path(
        '../data')); args=ap.parse_args()
    r=random.Random(args.seed); out=args.out; out.mkdir(parents=True,exist_ok=True)
    seen=set(); train=[]; val=[]
    # Unique full passages, with identical per-stage token budgets.
    for stage in STAGES:
        for dest,budget in [(val,max(100,args.tokens//100//4)),(train,args.tokens//4)]:
            count=0
            while count<budget:
                s=world(r,stage)
                if s in seen: continue
                seen.add(s); dest.append({'stage':stage,'text':s}); count+=len(tokens(s))
    r.shuffle(train); r.shuffle(val)
    test=probes(random.Random(args.seed+1))
    # Remove any evaluation pair for which a completed probe occurs verbatim in pretraining.
    contaminated={t['pair_id'] for t in test if t['prompt'].replace('[MASK]',t['answer']) in seen}
    test=[t for t in test if t['pair_id'] not in contaminated]
    for name,rows in [('train',train),('validation',val),('reasoning_test',test)]:
        with (out/(name+'.jsonl')).open('w') as f:
            for row in rows: f.write(json.dumps(row)+'\n')
    with (out/'train.txt').open('w') as f:
        for row in train: f.write(row['text']+'\n')
    vocab=sorted({t for row in train for t in tokens(row['text'])})
    (out/'vocab.json').write_text(json.dumps(['[PAD]','[UNK]','[MASK]','[CLS]','[SEP]']+vocab,indent=2)+'\n')
    stats={'seed':args.seed,'train_passages':len(train),'train_tokens':sum(len(tokens(x['text'])) for x in train),'validation_passages':len(val),'validation_tokens':sum(len(tokens(x['text'])) for x in val),'vocabulary_including_special_tokens':len(vocab)+5,'test_probes':len(test),'removed_test_pairs':len(contaminated),'train_validation_exact_overlap':len({x['text'] for x in train}&{x['text'] for x in val}),'test_tasks':{k:sum(t['task']==k for t in test) for k in sorted({t['task'] for t in test})}}
    assert all(t['answer'] in vocab and t['prompt'].count('[MASK]')==1 for t in test)
    (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n'); print(json.dumps(stats,indent=2))
if __name__=='__main__': main()
