"""Check manuscript coverage, runnable entry points, and safe CLI dispatch."""
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('two_module_network', 'four_module_network')
SECTIONS = [r for p in PACKAGES for r in json.loads((ROOT/p/'sections.json').read_text())]


@pytest.mark.requires_files("paper/brain-wide representations/template.tex")
def test_every_manuscript_method_and_appendix_subsection_has_one_entry():
    tex = (ROOT/'paper/brain-wide representations/template.tex').read_text()
    method_labels = []
    for m in re.finditer(r'\\paragraph\{\\bfseries Methods:', tex):
        prior = re.findall(r'\\label\{(methods:[^}]+)\}', tex[:m.start()])
        method_labels.append(prior[-1])
    appendix_labels = []
    for m in re.finditer(r'\\appsub(?:sub)?section\{', tex):
        appendix_labels.append(re.search(r'\\label\{(app:[^}]+)\}', tex[m.end():])[1])
    assert [r['label'] for r in SECTIONS if r['kind']=='methods'] == method_labels
    assert [r['label'] for r in SECTIONS if r['kind']=='appendix'] == appendix_labels
    assert len({r['label'] for r in SECTIONS}) == len(SECTIONS)


@pytest.mark.parametrize('section', SECTIONS, ids=lambda r:r['label'])
def test_sections_are_importable_and_describe_without_executing(section,capsys):
    module = importlib.import_module(section['module'])
    module.main(['describe'])
    description = json.loads(capsys.readouterr().out)
    assert description['label'] == section['label']
    assert description['actions'] == section['actions']
    assert Path(module.__file__).resolve() == ROOT/section['script']
    for action in section['actions'].values():
        assert importlib.util.find_spec(action['module']) is not None
    for source,symbol in section['components']:
        assert hasattr(importlib.import_module(source),symbol), (source,symbol)
    with pytest.raises(SystemExit) as help_exit:
        module.main(['--help'])
    assert help_exit.value.code == 0


@pytest.mark.parametrize('package', PACKAGES)
def test_dispatch_preserves_fixed_arguments_and_restores_argv(package,monkeypatch):
    cli=importlib.import_module(package+'._support.section_cli')
    calls=[]
    previous=sys.argv
    def execute(module,**kwargs):
        calls.append((module,sys.argv.copy()))
        raise RuntimeError('backend sentinel')
    monkeypatch.setattr(cli.runpy,'run_module',execute)
    section={'title':'fixture','note':'','components':[], 'actions':{'fit':{'module':'example','args':['--stage','decoding']}}}
    with pytest.raises(RuntimeError,match='backend sentinel'):
        cli.main(section,['fit','--seeds','2'])
    assert calls==[('example',['example','--stage','decoding','--seeds','2'])]
    assert sys.argv is previous


def test_shared_kernel_paths_and_model_aliases_still_resolve():
    for package in PACKAGES:
        model=importlib.import_module(package+'.dc2')
        assert importlib.import_module(package+'.predictive_communication') is model
        paths=importlib.import_module(package+'._paths')
        assert paths.ROOT==ROOT
    from four_module_network._support import _manuscript
    assert _manuscript.ASSETS==ROOT/'four_module_network/manuscript_assets'
    from two_module_network._support.factorial import inverse_controller
    assert (Path(inverse_controller.__file__).parents[2]/'task_config.json').is_file()
