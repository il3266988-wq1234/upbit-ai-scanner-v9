import importlib.util
import math
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone

# Streamlit is only needed by the UI; tests exercise the analysis core offline.
sys.modules.setdefault('streamlit', types.ModuleType('streamlit'))
MODULE_PATH = '/mnt/data/upbit_work/upbit_ai_scanner_final.py'
spec = importlib.util.spec_from_file_location('upbit_scanner_review', MODULE_PATH)
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)


class ScannerReviewTests(unittest.TestCase):
    def test_rsi_flat_is_neutral(self):
        self.assertEqual(scanner.rsi([100.0] * 20, 14)[-1], 50.0)

    def test_rsi_only_rises_is_100(self):
        self.assertEqual(scanner.rsi(list(range(1, 21)), 14)[-1], 100.0)

    def test_rsi_only_falls_is_zero(self):
        self.assertEqual(scanner.rsi(list(range(20, 0, -1)), 14)[-1], 0.0)

    def test_rsi_mixed_values_stay_bounded(self):
        values = [100, 101, 100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107]
        value = scanner.rsi(values, 14)[-1]
        self.assertGreaterEqual(value, 0)
        self.assertLessEqual(value, 100)

    def test_rsi_upward_cross(self):
        self.assertTrue(scanner.cross_up([39, 40], 40))
        self.assertFalse(scanner.cross_up([40, 41], 40))
        self.assertFalse(scanner.cross_up([41, 39], 40))

    def test_candle_completion_boundary(self):
        scan = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
        rows = [self.row('2026-12-16T08:00:00'), self.row('2026-12-16T12:00:00')]
        self.assertEqual(len(scanner.completed_rows(rows, 240, scan)), 1)

    def test_forming_snapshot_detects_current_4h_candle(self):
        scan = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
        rows = [self.row('2026-12-16T08:00:00'), self.row('2026-12-16T12:00:00')]
        self.assertTrue(scanner.forming_snapshot(rows, 240, scan)['available'])

    def test_only_4h_analysis_includes_forming_candle(self):
        scan = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
        for minutes, count in ((60, 80), (240, 160), (1440, 65)):
            rows = self.make_rows(minutes, count, scan)
            result = scanner.interval_analysis('KRW-TEST', '', minutes, count, scan, prefetched_rows=rows)
            if minutes == 240:
                self.assertTrue(result['live_included'])
                self.assertEqual(result['analysis_count'], result['completed_count'] + 1)
            else:
                self.assertFalse(result['live_included'])
                self.assertEqual(result['analysis_count'], result['completed_count'])


    def test_3d_gradual_pattern_uses_only_completed_4h_candles(self):
        scan = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
        rows = self.make_rows(240, 40, scan)
        completed = scanner.completed_rows(rows, 240, scan)
        # 진행봉을 극단적으로 높여도 완성봉 기반 패턴 입력에는 포함되지 않아야 한다.
        live = scanner.forming_snapshot(rows, 240, scan)
        self.assertTrue(live['available'])
        self.assertEqual(len(completed), 39)
        self.assertEqual(completed[-1]['candle_date_time_utc'], rows[-2]['candle_date_time_utc'])
        baseline = scanner.gentle_uptrend_3d(completed)
        integrated = scanner.interval_analysis('KRW-TEST', '', 240, 40, scan, prefetched_rows=rows)
        self.assertEqual(integrated['gradual_uptrend_3d'], baseline)
        # 패턴 함수에 전달되는 데이터가 completed인 이상 진행봉은 입력에 포함되지 않는다.
        repeated = scanner.gentle_uptrend_3d(completed)
        self.assertEqual(baseline, repeated)


    def test_fetch_candles_paginates_without_duplicate_boundary(self):
        pages = [
            [self.row('2026-12-16T12:00:00'), self.row('2026-12-16T11:00:00')],
            [self.row('2026-12-16T10:00:00')],
        ]
        calls = []
        original = scanner.api_get
        def fake_api_get(path, params=None, retries=5):
            calls.append(dict(params or {}))
            return pages.pop(0)
        scanner.api_get = fake_api_get
        try:
            got = scanner.fetch_candles('/candles/minutes/60', 'KRW-TEST', 3)
        finally:
            scanner.api_get = original
        self.assertEqual([x['candle_date_time_utc'] for x in got],
                         ['2026-12-16T10:00:00', '2026-12-16T11:00:00', '2026-12-16T12:00:00'])
        self.assertEqual(calls[0]['count'], 3)
        self.assertEqual(calls[1]['to'], '2026-12-16T11:00:00')

    def test_three_day_low_rsi_sideways_pattern(self):
        rows = [self.row(f'2026-12-{i:02d}T00:00:00', 100 + (i % 2) * 0.2) for i in range(1, 19)]
        # 최근 18개 완성 4시간봉 RSI가 모두 25~35 안에서 움직이면 검색
        values = [30.0 + (i % 3) for i in range(18)]
        result = scanner.rsi_low_consolidation_3d(rows, values)
        self.assertTrue(result['matched'])
        self.assertGreaterEqual(result['rsi_min'], 25)
        self.assertLessEqual(result['rsi_max'], 35)
        self.assertLessEqual(result['rsi_spread'], 10)

    def test_three_day_low_rsi_sideways_rejects_values_outside_25_35(self):
        rows = [self.row(f'2026-12-{i:02d}T00:00:00', 100 + (i % 2) * 0.2) for i in range(1, 19)]
        values = [30.0] * 17 + [36.0]
        self.assertFalse(scanner.rsi_low_consolidation_3d(rows, values)['matched'])

    def test_three_day_low_rsi_sideways_rejects_high_rsi(self):
        rows = [self.row(f'2026-12-{i:02d}T00:00:00', 100 + (i % 2) * 0.2) for i in range(1, 19)]
        values = [48.0 + (i % 3) for i in range(18)]
        self.assertFalse(scanner.rsi_low_consolidation_3d(rows, values)['matched'])

    def test_session_is_reused_per_thread(self):
        first = scanner._thread_session()
        second = scanner._thread_session()
        self.assertIs(first, second)

    @staticmethod
    def row(ts, price=100.0):
        return {'candle_date_time_utc': ts, 'opening_price': price,
                'high_price': price + 1, 'low_price': price - 1,
                'trade_price': price, 'candle_acc_trade_volume': 10}

    @classmethod
    def make_rows(cls, minutes, count, scan):
        if minutes == 1440:
            current = scan.replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            current = scan.replace(minute=(scan.minute // minutes) * minutes, second=0, microsecond=0)
        rows = []
        for i in range(count - 1, 0, -1):
            dt = current - timedelta(minutes=minutes * i)
            price = 100 + i * 0.05 + math.sin(i / 3) * 0.5
            rows.append(cls.row(dt.strftime('%Y-%m-%dT%H:%M:%S'), price))
        rows.append(cls.row(current.strftime('%Y-%m-%dT%H:%M:%S'), 100 + count * 0.05))
        return rows


if __name__ == '__main__':
    unittest.main(verbosity=2)
