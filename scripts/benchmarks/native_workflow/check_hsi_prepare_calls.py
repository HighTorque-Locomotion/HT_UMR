"""Local source-derived oracle for successful HSI preparation call counts.

Extracts the actual new branch and train dispatcher; replaces expensive build
and train bodies with counters. The original Python branch runs unchanged with
counter callbacks. This complements the failure-order integration fixture.
"""
import argparse
import ast
import json
import re
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
p.add_argument('--cxx', default='c++')
a = p.parse_args()

def block(text, marker):
    start = text.index(marker)
    opening = text.index('{', start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]

hsi = (a.root / 'native/src/hsi_pipeline.cpp').read_text()
pipeline = (a.root / 'native/src/pipeline.cpp').read_text()
branch = block(hsi, 'else if (!compatible && !dry)').removeprefix('else ')
dispatch = block(pipeline, 'if (stage == "all" || stage == "train")')
build_dispatch = re.search(r'if \(stage == "all" \|\| stage == "build"\)\s+build\(\);', pipeline).group()
tree = ast.parse((a.root / 'scripts/humanoid_retarget_pipeline_hsi_hoi.py').read_text())
original = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'not slots_compatible and (not args.dry_run)')
expected = []
for compatible in (False, True):
    for dry in (False, True):
        counts = [0, 0]
        def build(*args, **kwargs):
            counts[0] += 1
            return 'dataset'
        def train(*args, **kwargs):
            counts[1] += 1
            return 'slots'
        env = dict(slots_compatible=compatible, config={},
                   args=SimpleNamespace(dry_run=dry, force_build=True, force_train=True),
                   build_correspondence_dataset=build, train_correspondence=train)
        exec(compile(ast.Module(body=[original], type_ignores=[]), '<original>', 'exec'), env)
        expected.append(counts)
cpp = '''#include <iostream>
#include <string>
struct Flag { bool truth() const { return false; } };
Flag get(int, const char*) { return {}; }
namespace fs { bool exists(int) { return false; } }
int main() {
for(bool compatible : {false,true}) for(bool dry : {false,true}) {
int builds=0,trains=0,config=0,options=0,dataset=0;
auto build=[&] { ++builds; };
auto train=[&] { ++trains; };
auto run=[&](int, std::string stage, int) {
''' + build_dispatch + dispatch + '''
};
''' + branch + '''
std::cout << builds << " " << trains << "\\n";
}
}
'''
with tempfile.TemporaryDirectory(prefix='hsi-prepare-calls-') as temp:
    source = Path(temp) / 'check.cpp'
    binary = Path(temp) / 'check'
    source.write_text(cpp)
    subprocess.run([a.cxx, '-std=c++20', str(source), '-o', str(binary)], check=True)
    actual = [list(map(int, line.split())) for line in
              subprocess.check_output([str(binary)], text=True).splitlines()]
assert actual == expected, (actual, expected)
assert expected == [[1, 1], [0, 0], [0, 0], [0, 0]]
print(json.dumps(dict(cases=4, exact=True, build_train_calls=actual,
                     scope='Nonshared preparation branch and real train dispatcher; successful stubbed operations')))
