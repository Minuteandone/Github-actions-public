"""Combine the two runs without retraining, include the report, and check hashes."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
from zipfile import ZipFile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(target, original, extension):
    target.mkdir()
    project = Path('gpt2-lineage')
    results = project / 'results'
    working = results / 'working-files.zip'
    with ZipFile(working) as z:
        if z.testzip() is not None:
            raise ValueError('Invalid supplementary archive')
        for entry in z.namelist():
            if Path(entry).is_absolute() or '..' in Path(entry).parts:
                raise ValueError('Unexpected member path')
        z.extractall(target)
    for name, expected in json.loads((target/'source_hashes.json').read_text()).items():
        if sha(Path(name)) != expected:
            raise ValueError('Unexpected source file ' + name)
        dst = target/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(name, dst)
    shutil.copy2(project/'README.md', target/project/'README.md')
    shutil.copy2(results/'The-Last-Generation.html',target)
    shutil.copy2(results/'assemble.py',target)
    shutil.copy2('.github/workflows/gpt2-bundle.yml',target/'.github/workflows/gpt2-bundle.yml')
    subprocess.run([sys.executable, str(target/'combine.py'), str(original), str(extension),
                    str(target/'official')],check=True)
    if sha(results/'metrics.csv') != sha(target/'official/report/metrics.csv'):
        raise ValueError('Metrics changed since verification')
    notes = target/'NOTES.md'
    notes.write_text(notes.read_text().split('\n\n',1)[1])
    files = sorted(p for p in target.rglob('*') if p.is_file())
    weights = list((target/'official').rglob('*.weights.safetensors'))
    assert len(weights)==27
    print(len(files),'files and',len(weights),'official checkpoints (G1 shared)')
    (target/'SHA256SUMS.txt').write_text(''.join(
        sha(p)+'  '+p.relative_to(target).as_posix()+'\n' for p in files))


if __name__ == '__main__':
    assemble(*(Path(x) for x in sys.argv[1:]))
