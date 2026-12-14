"""Local table remapping and text identifiers, including downloaded predictions."""
import csv
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from battlab.analysis import RunData
from battlab.metrics import recompute
from battlab.review.bundle import cv_rows
from battlab.storage import Store
from battlab.tools import Context


class TableImportUX(unittest.TestCase):
    def setUp(self):
        self.store = Store(self.enterContext(tempfile.TemporaryDirectory(prefix='battlab_import_')))
        with patch('battlab.storage.Store', return_value=self.store), patch.object(sys, 'path', sys.path.copy()):
            app = runpy.run_path(str(ROOT / 'apps/api/main.py'))['app']
        self.client = self.enterContext(TestClient(app))
        self.registry = app.state.agent.registry

    def upload(self, name, raw):
        upload = self.client.post('/api/imports', files={'file': (name, raw)})
        self.assertEqual(upload.status_code, 201, upload.text)
        url = '/api/imports/' + upload.json()['import_id']
        return url + '/confirm', self.client.get(url + '/preview').json()

    def train(self, url, config):
        result = self.client.post(url, json=config)
        self.assertEqual(result.status_code, 201, result.text)
        card = result.json()
        sid = card['dataset_id']
        exp = self.client.post('/api/experiments', json={'dataset_id': sid, 'mode': 'local'}).json()
        ctx = Context(exp['id'], exp['active_branch_id'])
        spec = {'dataset_id': sid, 'models': ['ridge'], 'eval_mode': 'cv5_and_test'}
        run = self.registry.call('run_experiment', {'config': spec}, ctx)['runs'][0]
        return card, ctx, run

    def test_manual_mapping_download_and_diagnostics_preserve_distinct_ids(self):
        frame = pd.read_csv(ROOT / 'data/samples/synthetic_features.csv')
        names = ['01', '1', '001'] + [f'{n:02d}' for n in range(4, len(frame) + 1)]
        frame.cell_id = names
        frame = frame.rename(columns={'cell_id': '编号', 'cycle_life': '寿命_圈'})
        url, preview = self.upload('manual.csv', frame.to_csv(index=False).encode())
        self.assertEqual([r['编号'] for r in preview['sample']], names[:10])
        config = preview['inferred']
        mapping = config['mapping']
        self.assertTrue({'编号', '寿命_圈'} <= set(mapping['features']))
        mapping.update(entity='编号', target='寿命_圈')
        denied = self.client.post(url, json=config)
        self.assertEqual(denied.status_code, 400)
        self.assertIn('不能复用', denied.json()['detail'])
        mapping['features'] = list(frame.columns[2:])
        card, ctx, run = self.train(url, config)
        self.assertEqual(list(card['feature_names'].values()), mapping['features'])
        data = RunData(self.registry, run['run_id'], ctx)
        self.assertEqual(recompute(data.path / 'predictions.csv'), run['metrics'])
        artifact = self.store.rows("SELECT id FROM artifacts WHERE run_id=? AND kind='predictions.csv'",
                                   (run['run_id'],))[0]
        download = self.client.get('/api/artifacts/' + artifact['id'])
        self.assertEqual(download.content, (data.path / 'predictions.csv').read_bytes())
        rows = list(csv.DictReader(io.StringIO(download.text)))
        self.assertCountEqual([r['cell_id'] for r in rows], names)
        cv = cv_rows(data.path / 'predictions.csv')
        self.assertCountEqual(cv.cell_id, data.train.cell_id)
        expected = frame.set_index('编号')
        tools = f'/api/experiments/{ctx.experiment_id}/tools/'
        seen = []
        for split in ('cv5_oof', 'test'):
            ids = [r['cell_id'] for r in rows if r['split'] == split]
            actual = [item for _, _, _, valid, _ in data.partitions(split) for item in valid.cell_id]
            self.assertCountEqual(actual, ids)
            errors = self.client.post(tools + 'inspect_errors', json={
                'run_id':run['run_id'], 'evaluation':split, 'top_k':42}).json()['cells']
            self.assertCountEqual([r['cell_id'] for r in errors], ids)
            for item in errors:
                cell = item['cell_id']
                seen.append(cell)
                self.assertEqual(item['y_true'], expected.at[cell, '寿命_圈'])
                self.assertAlmostEqual(item['features']['feature_0'], expected.at[cell, 'capacity_ah'])
        self.assertCountEqual(seen, names)
        plot = self.client.post(tools + 'plot_artifacts', json={
            'kind':'pred_vs_true', 'run_ids':[run['run_id']]}).json()
        self.assert_png(plot)
        self.assertFalse(self.store.rows('SELECT id FROM llm_calls'))

    def assert_png(self, plot):
        image = self.client.get('/api/artifacts/' + plot['artifacts'][0]['artifact_id'])
        self.assertEqual(image.content[:8], b'\x89PNG\r\n\x1a\n')

    def test_excel_remap_updates_warnings_and_preserves_selected_curve(self):
        names = ['01', '1', '001', '04', '05', '06', '07']
        rows = [(cell, 0, step, 1.1-i*.01-step*.001, 80+i)
                for i, cell in enumerate(names) for step in range(1, 5)]
        frame = pd.DataFrame(rows, columns=['cell_id','cycle','实测循环','capacity_ah','life'])
        stream = io.BytesIO()
        frame.to_excel(stream, index=False, engine='openpyxl')
        url, preview = self.upload('curves.xlsx', stream.getvalue())
        self.assertIn('重复实体', preview['warnings'][0])
        self.assertEqual(preview['warning_roles'][0], ['entity', 'cycle'])
        config = preview['inferred']
        config['mapping']['cycle'] = '实测循环'
        config['observation_n'] = 3
        card, ctx, _ = self.train(url, config)
        self.assertEqual(card['phenomena'], [])
        self.assertEqual(card['feature_names'], {})
        for i, cell in enumerate(names[:3]):
            curves = self.registry.engine.datasets.curves(card['dataset_id'], cell)
            self.assertAlmostEqual(curves.max_Qd_Ah.iloc[0], 1.099-i*.01)
            plot = self.registry.call('plot_artifacts', {'kind':'cell_capacity_curve',
                'dataset_id':card['dataset_id'], 'cell_id':cell, 'first_n':3}, ctx)
            self.assertEqual(plot['diagnostics']['cell_id'], cell)
            self.assert_png(plot)

    def test_ambiguous_id_and_target_candidates_are_not_default_inputs(self):
        frame = pd.read_csv(ROOT / 'data/samples/synthetic_features.csv')
        frame['id'] = range(len(frame))
        frame['target'] = frame.cycle_life
        _, preview = self.upload('aliases.csv', frame.to_csv(index=False).encode())
        self.assertEqual(preview['candidates'], {
            'entity':['cell_id', 'id'], 'target':['cycle_life', 'target']})
        self.assertEqual(preview['inferred']['mapping']['features'],
                         ['capacity_ah', 'early_slope', 'resistance_mohm'])
