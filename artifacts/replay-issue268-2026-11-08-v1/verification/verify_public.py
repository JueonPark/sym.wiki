import hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path
from urllib.request import urlopen
r=Path(__file__).resolve().parent;aid='replay-issue268-2026-11-08-v1'
url='https://raw.githubusercontent.com/wiki/JueonPark/sym/artifacts/'+aid+'/manifest.json'
manifest=json.load(urlopen(url));(r/'download-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def run(args,log,cwd=None,env=None):
    with (r/log).open('w') as out:
        subprocess.run(args,cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    print(log,': passed',flush=True)
run([sys.executable,'-B','-S',str(r/'fetch_artifact.py'),url,'--output',str(r)],'download.log')
root=r/manifest['extracted_directory']
assert not root.exists()
with tarfile.open(r/manifest['name']) as t:t.extractall(r)
compiler=r/'compiler/sym-issue265-2026-11-07-v1/runtime/reviewed/sym/tools/sym-reloc-export'
run([sys.executable,'-B','-S','scripts/verify.py','.','--compiler',str(compiler)],'inventory.log',root)
repro=r/'reproduced'
run([sys.executable,'-B','-S','source/bench/issue268/analyze.py','evidence/qualification','--output',str(repro/'measurements.json')],'analysis.log',root)
for kind in ('tables','results'):
    run([sys.executable,'-B','-S','scripts/render_'+kind+'.py',str(repro),str(repro/(kind.upper()+'.md'))],kind+'.log',root)
checks={}
for name in ('measurements.json','measurements.md','comparisons.json','parent-targets.json','supplements.json','TABLES.md','RESULTS.md'):
    expected=root/('source/bench/issue268' if name in ('TABLES.md','RESULTS.md') else 'evidence/analysis')/name
    actual=repro/name
    assert actual.read_bytes()==expected.read_bytes(),name
    checks[name]=hashlib.sha256(actual.read_bytes()).hexdigest()
print('Seven analysis/report files reproduce byte-for-byte',flush=True)
env=dict(os.environ);env.pop('PYTHONPATH',None);env['LD_LIBRARY_PATH']=str(root/'runtime/libreloc');env['CUDA_VISIBLE_DEVICES']='0'
run(['/tmp/sym-210-venv/bin/python','-B',str(root/'scripts/verify_runtime.py'),str(root),'--compiler',str(compiler),'--receipt',str(r/'runtime-verification.json')],'runtime.log','/tmp',env)
receipt=dict(schema=1,date='2026-11-08',artifact_id=aid,manifest_url=url,archive_sha256=manifest['sha256'],archive_bytes=manifest['bytes'],source_revision=manifest['source_commit'],measurement_revision=(root/'MEASUREMENT_REVISION').read_text().strip(),anonymous_download=True,inventory_files=len(json.loads((root/'SHA256-MANIFEST.json').read_text())['files']),canonical_python=list(sys.version_info[:3]),byte_identical_files=checks,runtime=json.loads((r/'runtime-verification.json').read_text()),compiler_dependency_sha256=hashlib.sha256((r/'compiler/sym-issue265-2026-11-07-v1.tar.gz').read_bytes()).hexdigest(),scope='Published-byte integrity, saved-data reproduction and relocated functional checks; not a new timing campaign')
(r/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Public verification complete',flush=True)
