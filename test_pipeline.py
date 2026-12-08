import unittest
import numpy as np
import pandas as pd
from pipeline import FEATURES, build_features, demo_history, fit_pipeline, probability_up


class PipelineTests(unittest.TestCase):
    def test_latest_unknown_label_is_preserved(self):
        history = demo_history()
        data = build_features(history)
        self.assertEqual(data.index[-1], history.index[-1])
        self.assertTrue(pd.isna(data.Target.iloc[-1]))
        self.assertTrue(data.Target.iloc[:-1].notna().all())
        self.assertEqual(data.Target.iloc[-2], float(history.Close.iloc[-1] > history.Close.iloc[-2]))

    def test_indicators_do_not_read_future_prices(self):
        history = demo_history()
        prefix = build_features(history.iloc[:600])
        full = build_features(history)
        pd.testing.assert_frame_equal(prefix[FEATURES], full.loc[prefix.index, FEATURES])

    def test_flat_and_rising_prices_have_finite_features(self):
        history = demo_history()
        for close, expected_rsi in [(100.0, 50), (np.arange(len(history)) + 100, 100)]:
            history['Close'] = close
            history['Volume'] = 0
            data = build_features(history)
            self.assertTrue(np.isfinite(data[FEATURES].to_numpy()).all())
            self.assertEqual(data.RSI.iloc[-1], expected_rsi)

    def test_end_to_end_forecast_and_evaluation(self):
        data = build_features(demo_history())
        result = fit_pipeline(data)
        self.assertTrue(0 <= result['up_probability'] <= 1)
        self.assertTrue(0 <= result['accuracy'] <= 1)
        self.assertEqual(result['test_rows'], len(data) - 1 - int((len(data) - 1) * .8))

    def test_single_class_probability_mapping(self):
        class DownOnly:
            classes_ = np.array([0])
        np.testing.assert_array_equal(probability_up(DownOnly(), pd.DataFrame(index=[0, 1])), [0, 0])

    def test_short_or_invalid_history_fails_clearly(self):
        with self.assertRaises(ValueError):
            build_features(demo_history().head(20))
        with self.assertRaises(ValueError):
            fit_pipeline(build_features(demo_history().head(100)))


if __name__ == '__main__':
    unittest.main()
