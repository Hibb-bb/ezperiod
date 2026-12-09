"""Speed presets. One word for the user, the numbers live here.

``windows`` only matters for method="model": the window lengths (days) a star is cut at. Fewer lengths
are faster. The numbers below are placeholders until the speed and accuracy of each mix is measured.
"""

PRESETS = {
    "fast": dict(windows=(250.0,), top=3, oversample=10, harmonics=3),
    "balanced": dict(windows=(250.0, 2000.0), top=5, oversample=20, harmonics=4),
    "best": dict(windows=(250.0, 500.0, 1000.0, 2000.0), top=8, oversample=20, harmonics=4),
}
