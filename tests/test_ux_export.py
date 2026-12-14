"""A report must stay readable and must not append figures to the experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from battlab.ingestion.service import ImportConfig, Ingestion
from battlab.metrics import recompute
from battlab.orchestration.agent import Agent
from battlab.schemas import CreateExperiment, ExperimentConfig
from battlab.storage import Store
from battlab.tools import Context


def gfm_tables(path):
    """Parse with the same GFM plugins used by the workbench, not a regex."""
    script = """
        import {readFileSync} from 'node:fs';
        import {unified} from 'unified';
        import parse from 'remark-parse';
        import gfm from 'remark-gfm';
        const doc = unified().use(parse).use(gfm).parse(readFileSync(process.argv[1], 'utf8'));
        const tables = doc.children.filter(n => n.type === 'table').map(n =>
            n.children.map(row => row.children.map(c => c.children.map(t => t.value).join(''))));
        console.log(JSON.stringify(tables));
    """
    return json.loads(subprocess.check_output(
        ['node', '--input-type=module', '-e', script, str(path)], cwd=ROOT / 'apps/web'))


class ReportSharingTests(unittest.TestCase):
    def test_repeat_export_without_git_preserves_chart_list_and_table_cells(self):
        store = Store(self.enterContext(TemporaryDirectory(prefix='battlab_export_')))
        ingestion = Ingestion(store)
        sample = ROOT / 'data/samples/synthetic_features.csv'
        with sample.open('rb') as file:
            iid = ingestion.upload(sample.name, file)['import_id']
        card = ingestion.confirm(iid, ImportConfig.model_validate(ingestion.preview(iid)['inferred']))
        sid = card['dataset_id']
        agent = Agent(store)
        exp = agent.create(CreateExperiment(dataset_id=sid, mode='local', title='报告分享'))
        ctx = Context(exp['id'], exp['active_branch_id'])
        registry = agent.registry
        registry.call('create_branch', {'description': 'A | B\n保留前导零'}, ctx)
        run, = registry.engine.run(exp['id'], ctx.branch_id, ExperimentConfig(
            dataset_id=sid, models=['ridge'], eval_mode='cv5_and_test'))
        registry.call('plot_artifacts', {'kind': 'model_comparison', 'run_ids': [run.run_id]}, ctx)

        def canvas():
            return [a for a in store.snapshot(exp['id'])['artifacts'] if a['path'].endswith('.png')]

        before = canvas()
        self.assertEqual(len(before), 1)
        first = registry.call('render_report', {}, ctx)['manifest']
        first_file = Path(first['html_path'])
        original = first_file.read_bytes()
        self.assertEqual(canvas(), before)
        with patch.dict(os.environ, PATH=str(store.directory)):
            second = registry.call('render_report', {'branch_ids': [ctx.branch_id]}, ctx)['manifest']
        self.assertNotEqual(first['report_id'], second['report_id'])
        self.assertEqual(original, first_file.read_bytes())
        self.assertEqual(canvas(), before)
        self.assertEqual(second['code_version'], 'unavailable')
        self.assertIsNone(second['working_tree_modified'])
        page = Path(second['html_path']).read_text(encoding='utf-8')
        self.assertIn('代码版本不可用', page)
        self.assertEqual(page.count('data:image/png;base64,'), 2)
        figures = [a for a in second['artifact_manifest'] if a.get('scope') == 'report']
        self.assertEqual({a['kind'] for a in figures}, {'model_comparison', 'pred_vs_true'})
        for item in figures:
            path = Path(item['path'])
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent, Path(second['html_path']).parent)
            self.assertEqual(item['run_ids'], [run.run_id])
        verified = recompute(second['runs'][0]['predictions_source'])
        self.assertEqual(verified, second['runs'][0]['metrics'])
        tables = gfm_tables(second['markdown_path'])
        self.assertEqual(len(tables), 2)
        for (header, row), metrics in zip(tables, verified.values(), strict=True):
            values = dict(zip(header, row, strict=True))
            self.assertEqual(values['分支'], 'A | B 保留前导零')
            self.assertEqual(values['RMSE'], f"{metrics['RMSE']:.3f}")
            self.assertEqual(values['MAE'], f"{metrics['MAE']:.3f}")
