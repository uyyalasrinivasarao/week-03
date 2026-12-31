"""Run both algorithms and the tests, then show the two images."""
import shutil
import sys

import matplotlib.pyplot as plt

import classification
import regression
import run_tests

shutil.rmtree(regression.OUT, ignore_errors=True)  # remove old outputs
r, c = regression.regression(), classification.classification()
regression.report(r)
print()
classification.report(c)
print()
run_tests.run(r, c)
regression.plot(r)
classification.plot(c)
print(f"\nImages saved in: {regression.OUT}")
if "--no-show" not in sys.argv:
    plt.show()
