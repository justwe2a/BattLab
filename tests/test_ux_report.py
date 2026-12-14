"""Regression checks for the user's executed goal and task-specific observation times."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from battlab.report_view import protocol_condition
from battlab.reports import report_goals
from battlab.orchestration.agent import plan_card
from battlab.schemas import Plan, ExperimentConfig


class ReportExperienceTests(unittest.TestCase):
    def test_dynamic_targets_ignore_legacy_early_window_and_unused_horizon(self):
        config = dict(window='official_11_101', sampling_step=100, soh_horizon=50)
        protocol = dict(sampling_step=100, soh_horizon=50)
        rul = protocol_condition(dict(config, target_kind='remaining_cycles'), protocol)
        self.assertIn('截至观测圈 t 的历史', rul)
        self.assertIn('T_eol − t', rul)
        self.assertNotIn('提前', rul)
        self.assertNotIn('11/101', rul)
        card = plan_card(Plan(goal='动态 RUL', config=ExperimentConfig(target_kind='remaining_cycles', **config)))
        self.assertIn('T_eol − t', card)
        self.assertNotIn('SOH', card)

        soh_config = dict(config, target_kind='soh')
        soh = protocol_condition(soh_config, dict(sampling_step=75, soh_horizon=25))
        self.assertIn('步长 75 圈', soh)
        self.assertIn('提前 25 圈', soh)
        self.assertNotIn('11/101', soh)
        self.assertIn('提前 50 圈', protocol_condition(soh_config, {}))
        life = protocol_condition(dict(config, target_kind='total_life'), {})
        self.assertIn('11/101', life)
        self.assertNotIn('提前', life)

    def test_report_keeps_executed_goals_and_legacy_runs_only(self):
        def msg(bid, role, **payload):
            return dict(branch_id=bid, role=role, payload=payload, created_at='2026-12-01')

        exp = dict(messages=[
            msg('a', 'plan', version=1, goal='含测试'),
            msg('a', 'plan', version=2, goal='只做五折'),
            msg('a', 'event', stage='user_confirmed', plan_version=1, executed_plan_version=2),
            msg('a', 'confirmation', plan_version=1, executed_plan_version=2),
            msg('a', 'plan', version=3, goal='已撤回'),
            msg('a', 'plan_cancelled'),
            msg('b', 'plan', version=2, goal='另一分支'),
            msg('b', 'confirmation', plan_version=2),
            msg('c', 'plan', goal='旧实验无版本'),
            msg('d', 'plan', version=4, goal='仅待确认'),
        ], runs=[dict(branch_id='c', created_at='2026-12-02')])
        self.assertEqual(report_goals(exp, ['a', 'c', 'd']), ['只做五折', '旧实验无版本'])
        self.assertEqual(report_goals(exp, ['b']), ['另一分支'])
