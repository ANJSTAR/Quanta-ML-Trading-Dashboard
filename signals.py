"""Pure signal rules independent of the UI and data provider."""
import math


def select_signal(up_probability, threshold):
    if not math.isfinite(up_probability) or not 0 <= up_probability <= 1:
        raise ValueError("UP probability must be between zero and one.")
    if not 0.5 < threshold <= 1:
        raise ValueError("Threshold must be greater than 50% and at most 100%.")
    if up_probability >= threshold:
        return "BUY", up_probability
    if 1 - up_probability >= threshold:
        return "SHORT", 1 - up_probability
    return "NO TRADE", max(up_probability, 1 - up_probability)
