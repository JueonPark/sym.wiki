import os, sys, json
from pathlib import Path
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0, os.environ['SYM_267_SOURCE'])
from cases import make_case
from test_controls import bind, equal_bits
from reloc_torch import CompilerClient
from _folding_native import Runner
runtime=Path(os.environ['SYM_267_RUNTIME'])
maps=Path('/proc/self/maps').read_text()
actual={line.split()[-1] for line in maps.splitlines() if 'libreloc_runtime.so' in line}
assert actual=={str(runtime/'libreloc/libreloc_runtime.so')}, actual
result=[]
for family in ('rank3_chain','dequant_transpose'):
    case=make_case(family,17,13,outer=5)
    output=torch.empty(case.shapes[-1],dtype=getattr(torch,case.dtypes[-1]))
    runner=Runner([bind(CompilerClient.from_environment(),case.recipe,case)],1)
    runner.run([case.source.numpy(),output.numpy()])
    equal_bits(output,case.reference(case.source))
    result.append(dict(family=family,kernels=runner.kernels(),correct=True))
print(json.dumps(dict(runtime=str(runtime),cases=result)))
