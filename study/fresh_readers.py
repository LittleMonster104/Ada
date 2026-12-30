"""Fresh end-to-end run, independent of the authors' selection cache.

Uses the archived extension protocol on a new locally generated sender cache.
Unlike validation.py, the expected sender hash comes from this user's replay,
not from the paper. The original frozen artifacts are never overwritten.
"""
from pathlib import Path
import argparse,sys,shutil,tempfile,importlib.util,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import validation,senders,experiment as e
from panel import digest, require


def rerun(paths,dev,sender_cache,reader_cache,live,output):
    # Verify all request signatures, policy fits, score and execution seals in
    # the supplied local cache before using any of its sentence selections.
    replay=senders.collect(paths,sender_cache,False)
    with tempfile.TemporaryDirectory() as staging:
        root=Path(staging)
        for name in ('validation.py','experiment.py','panel.py','controls.py','senders.py'):
            shutil.copyfile(HERE/name,root/name)
        e.save(root/'sender_results.json',replay)
        # The existing script pins a frozen run. Use a fresh module instance
        # and bind both its report directory and provenance check to this run.
        spec=importlib.util.spec_from_file_location('local_replication',HERE/'validation.py')
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        runner.HERE=root;runner.PRIOR=digest(replay)
        result=runner.run(paths,dev,reader_cache,live,sender_cache)
        require(result['config']['prior']==digest(replay),'wrong run')
        if output:e.save(output,result)
        print('local sender:',digest(replay),'local reader:',digest(result),result['cost'])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('hot','mus','dev','sender_cache','reader_cache'):cli.add_argument(key,type=Path)
    cli.add_argument('--live',action='store_true');cli.add_argument('--output',type=Path)
    a=cli.parse_args();rerun(dict(hot=a.hot,mus=a.mus),a.dev,a.sender_cache,a.reader_cache,a.live,a.output)
