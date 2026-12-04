"""Code shared by every experiment:
  paths       the project root, the data folder and the code version
  data        images, target tables, the 224 px caches and their loaders
  backbones   each network as released or with a run's checkpoint, and its readouts
  features    the extraction loop: one feature file per network and target
  splits      grouped splits and k-shot draws
  heads       readouts, the readout rule, logistic regression and the other few-shot heads
  fewshot     evaluation over every readout, split, k and draw, and HAM10000 shots scored on ISIC 2018
  bootstrap   the hierarchical bootstrap, ISIC lesion units, and gains and levels from correctness arrays
  episodes    BSCD-FSL episodes
  linear_map  the linear-map test: a ridge map between two networks' features, scored as in the paper
The scripts from the screen to the reweighting test reach these through source_screen and credibility_checks
(S1.make_splits, S4.BootS, ...), which pass in their own settings at call time. The later scripts import them directly.
"""
