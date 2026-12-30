"""Complete the paired Verify-minus-Tree reader contrast on the remaining changed inputs."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from span_report import VERIFY,archive,ve,span,d,e,read

ARMS=('tree','verify')
ENDPOINT='Mean paired answer F1, Verify minus Tree across 2417 questions'


def changes(data):
    slates=ve.align(data['plan'],data['routes'])
    active={uid:{a:v[a] for a in ARMS} for uid,v in slates.items() if v['tree']!=v['verify']}
    prior={row['uid'] for tag in ('answers','sample') for row in data[tag]['rows']}
    remaining={uid:x for uid,x in active.items() if uid not in prior}
    d.require(len(active)==170 and len(prior)==192 and len(remaining)==155,'contrast population')
    policy=dict(endpoint=ENDPOINT,readers=list(ARMS),models=e.MODELS,options=e.OPTIONS,questions=d.digest(list(slates)),
                predictions=VERIFY['routes'],prior=[VERIFY['answers'],VERIFY['sample']],inputs=d.digest(remaining),
                caches=[span.DIGESTS['changed'],span.prev.EFFECT])
    return remaining,policy


def shared(args,folder):
    combined={}
    for path,name,expected in [(args.set_prior,'set_changed',span.DIGESTS['changed']),
                               (args.chain_prior,'chain_effect',span.prev.EFFECT)]:
        prior=read(HERE/(name+'.json'))
        d.require(d.digest(prior)==expected,'prior archive')
        records=[read(f) for f in sorted(path.glob('[0-9]*.json'))]
        d.require(d.digest([d.digest(z) for z in records])==prior['trace'],'prior response trace')
        for z in records:
            d.require(combined.setdefault(z['sig'],z)['reply']==z['reply'],'response conflict')
    for i,z in enumerate(combined.values()):
        e.save(folder/f'{i:04}.json',z)
    return d.digest([d.digest(z) for z in combined.values()])


def run(args):
    data=archive('verify',VERIFY)
    inputs,policy=changes(data)
    d.require(d.sha(args.dev)==span.rp.h.validation.DEV,'dev source')
    with args.dev.open() as f:
        keys={d.digest('musdev:'+r['id']):'musdev:'+r['id'] for r in map(json.loads,f)}
    d.require(d.digest(list(keys))==policy['questions'],'question order')
    d.require(bool(args.set_prior)==bool(args.chain_prior),'supply both prior caches or neither')
    with TemporaryDirectory() as work:
        args.prior=Path(work) if args.set_prior else None
        trace=shared(args,args.prior) if args.prior else None
        result=span.answers(args,keys,inputs,policy,trace)
    e.save(args.out,result)
    print('remaining',len(result['rows']),d.digest(result),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dev','cache','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--set-prior',type=Path)
    cli.add_argument('--chain-prior',type=Path)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--resume',action='store_true')
    run(cli.parse_args())
