"""Recompute the paper's ISIC 2018 test intervals, resampling lesions instead of images.

The paper's ISIC intervals resampled the 1,512 test images, separately for each of the five shot sets that score them
(S4._boot_ext). This script recomputes every ISIC interval the paper reports from the stored predictions, with the
classifier check's bootstrap (E10.Boot40). That bootstrap draws one resample of the 1,223 test lesions, shared by the
shot sets, and resamples seeds and shot sets as before. Nothing is refit, and the point estimates don't depend on the
resampling.

Each comparison is also rerun with the old bootstrap and checked against the result its own script printed (the file
and line are given with each row). A row that doesn't reproduce points to a wrong mapping, not a new result. The
script also rechecks by lesion every prediction in the paper's log that held on ISIC by an interval over images.

  run   -> pilot/out_s47/intervals.csv, predictions.csv, classes.csv and summary.txt (CPU)
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_PILOT = Path(__file__).resolve().parents[1]
for _d in [_PILOT.parent] + sorted((_PILOT.parent / "archive" / "paper-v1").glob("[1-9]_*")) + [_PILOT / "10_classifiers"]:
    sys.path.insert(0, str(_d))                  # common/, the paper's nine experiments, then 10_classifiers
import e1_pilot as P                 # noqa: E402
import e1_screen as S1               # noqa: E402
import e2_credibility as S4          # noqa: E402
import e10_classifiers as E10        # noqa: E402  (Boot40, isic_units, code_version)
import e7_stronger_networks as S22   # noqa: E402  (_get, _cmp)

OUT = P.ROOT / "pilot" / "out_s47"
S3, S6 = [0, 1, 2], [0, 1, 2, 3, 4, 5]
N_BOOT = 2000                        # e2_almost_surely's per-class bootstrap
DS, DV2S, DV2B = "vits_dino", "vits_dinov2", "vitb_dinov2"

# Each row: id, where the number is in the paper, minuend, subtrahend, seeds, the old result (gain, lo, hi) and the
# file that printed it. File paths are relative to pilot/, or to archive/paper-v1/ for the paper's nine folders.
# A side is (network, family), and a family other than "imagenet" gets "_s<seed>".
ROWS = [
    # Table 3, also in Sections 4.2 and 4.7. The classifier check printed both bootstraps (lo/hi and lo_new/hi_new).
    ("t3_plant", "Table 3", (DS, "plant"), (DS, "imagenet"), S6, (1.9232840907273379, 1.1817267250167838, 2.719861784268783),
     "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:2"),
    ("t3_disease2", "Table 3", (DS, "plant_disease2"), (DS, "imagenet"), S6,
     (2.9053669442502614, 1.8941369169409645, 3.905269349800706), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:3"),
    ("t3_species", "Table 3", (DS, "plant_species"), (DS, "imagenet"), S6,
     (0.32285479092151065, -0.32240914602742143, 0.9941561429845026), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:4"),
    ("t3_gray", "Table 3", (DS, "plant_gray"), (DS, "imagenet"), S6,
     (1.643036359246721, 1.0248153303860021, 2.324622663747974), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:5"),
    ("t3_blur", "Table 3", (DS, "plant_blur"), (DS, "imagenet"), S6,
     (1.4164449609499847, 0.7048837515330924, 2.158601081108593), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:6"),
    ("t3_shuf", "Table 3", (DS, "plant_shuf"), (DS, "imagenet"), S6,
     (0.6785659305532297, -0.16391888141164496, 1.5076415348330308), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:7"),
    ("t3_coil", "Table 3", (DS, "coil"), (DS, "imagenet"), S6,
     (0.5961240154941324, -0.16634282071520828, 1.3700917439820244), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:8"),
    ("t3_food", "Table 3", (DS, "food"), (DS, "imagenet"), S6,
     (-0.1470628037323679, -0.721033257183802, 0.43850861729727764), "10_classifiers/results_classifiers/lesion_level/isic_intervals.csv:9"),
    # Section 4.2
    ("dinov2s_plant", "4.2", (DV2S, "plant"), (DV2S, "imagenet"), S6,
     (2.241621566484234, 1.2845635825497197, 3.214598721606801), "2_is_the_gain_real/results_credibility/object_control_vits_dinov2_6seeds.csv:21"),
    ("dinov2s_food", "4.2", (DV2S, "food"), (DV2S, "imagenet"), S6,
     (1.3185244149096675, 0.14816998450695187, 2.449600090910899), "2_is_the_gain_real/results_credibility/object_control_vits_dinov2_6seeds.csv:23"),
    ("dinov2s_plant_food", "4.2", (DV2S, "plant"), (DV2S, "food"), S6,
     (0.9230971515745661, -0.18444152077538967, 2.1144551622307026), "2_is_the_gain_real/results_credibility/object_control_vits_dinov2_6seeds.csv:25"),
    ("dinob_plant", "4.2, Table 6", ("vitb_dino", "plant"), ("vitb_dino", "imagenet"), S3,
     (0.48787201094741794, 0.16610965325087226, 0.8342414075217711), "2_is_the_gain_real/results_second_dino/external.csv:2"),
    # Section 4.3
    ("dinov2b_38_species", "4.3", (DV2B, "plant"), (DV2B, "plant_species"), S6,
     (2.987765229605529, 1.7462227708401095, 4.165506350458958), "3_what_carries_the_gain/results_label_swaps_dinov2/gains.csv:6"),
    ("dinov2b_38_food", "4.3", (DV2B, "plant"), (DV2B, "food"), S6,
     (2.6301465644666524, 1.6529927891311569, 3.590821914565765), "3_what_carries_the_gain/results_label_swaps_dinov2/gains.csv:2"),
    ("dinov2b_binary_38", "4.3", (DV2B, "plant_disease2"), (DV2B, "plant"), S6,
     (-0.5141044130342806, -1.2463721120057816, 0.22401177927285154), "3_what_carries_the_gain/results_label_swaps_dinov2/gains.csv:30"),
    ("dinos_binary_38", "4.3", (DS, "plant_disease2"), (DS, "plant"), S6,
     (0.9820828535229235, 0.2681878058958454, 1.6971224222905499), "2_is_the_gain_real/results_credibility/object_control.csv:17"),
    ("layout", "4.3", (DS, "plant_gridshuf"), (DS, "plant_grid"), S6,
     (-1.4526402323242502, -2.156148798382619, -0.8111071599899454), "2_is_the_gain_real/results_credibility/edge_control.csv:11"),
    ("borders_unshuffled", "4.3", (DS, "plant_grid"), (DS, "plant"), S6,
     (0.32014164274824675, -0.17129229304633395, 0.8448326148665265), "2_is_the_gain_real/results_credibility/edge_control.csv:7"),
    ("borders_shuffled", "4.3", (DS, "plant_shuf"), (DS, "plant_gridshuf"), S6,
     (-0.11221957059810489, -0.5695009385707225, 0.28873202272191084), "2_is_the_gain_real/results_credibility/edge_control.csv:13"),
    ("standin", "4.3", ("s37", "standin"), ("s37", "imagenet"), S6,
     (2.4746709258728297, 1.7280085003642476, 3.2116783285989956), "9_reweighting/results_linear_stand_in/gains.csv:8"),
    ("standin_net", "4.3", ("s37", "plant_disease2"), ("s37", "imagenet"), S6,
     (2.9050452451965745, 1.89455568952056, 3.906308859698637), "9_reweighting/results_linear_stand_in/gains.csv:3"),
    # Section 4.3, "Is the task enough?". The synthetic-lesion pair runs of 15_pointing printed lesion-level intervals
    # (the wider of this bootstrap and a t-interval over seed means). No old interval exists.
    ("pairs_synth", "4.3", (DS, "pairs_synth"), (DS, "imagenet"), S6,
     (3.6313770429338676, None, None), "15_pointing/results_pointing/gains.csv:7"),
    ("pairs_synth_plants", "4.3", (DS, "pairs_synth"), (DS, "plant_disease2"), S6,
     (0.7260100986836064, None, None), "15_pointing/results_pointing/gains.csv:8"),
    ("pairs_synth_unpaired", "4.3", (DS, "pairs_synth"), (DS, "unpaired_synth"), S6,
     (1.38, None, None), "15_pointing/results_pointing/verdict.csv:5 (two decimals)"),
    # Section 4.6 and Table 8 (Appendix B)
    ("leaf_crop", "Table 8", (DS, "leaf_disease_crop"), (DS, "imagenet"), S6,
     (2.149845306091039, 1.4884831505760898, 2.8339877334009467), "5_good_sources/results_leaf_crop/gains.csv:2"),
    ("leaf", "Table 8", (DS, "leaf_disease"), (DS, "imagenet"), S6,
     (0.46084026359076324, 0.023267948887851116, 0.8474027938738495), "5_good_sources/results_second_leaf_dataset/gains.csv:2"),
    ("visa_crop", "Table 8", (DS, "visa_defect_crop"), (DS, "imagenet"), S6,
     (1.7810480308316279, 1.0702716289612648, 2.5220740268165605), "5_good_sources/results_defect_crop/gains.csv:2"),
    ("visa", "Table 8", (DS, "visa_defect"), (DS, "imagenet"), S6,
     (0.9613033920172243, 0.2787615198919859, 1.584591940217985), "5_good_sources/results_abnormality_sources/gains.csv:3"),
    ("visa_object", "Table 8", (DS, "visa_object"), (DS, "imagenet"), S6,
     (0.0018019858493800312, -0.418233247747114, 0.44122803778192043), "5_good_sources/results_abnormality_sources/gains.csv:5"),
    ("coil_blotch", "Table 8", (DS, "coil_blotch"), (DS, "imagenet"), S6,
     (1.3642933339292156, 0.24939637913662813, 2.4430608490620265), "5_good_sources/results_lesion_like_sources/gains.csv:6"),
    ("fruit_crop", "Table 8", (DS, "fruit_quality_crop"), (DS, "imagenet"), S6,
     (1.3396101587891407, 0.6165267180814046, 2.232807823767284), "5_good_sources/results_abnormality_sources/fruit_crop_gains.csv:3"),
    ("fish_disease", "Table 8", (DS, "fish_disease"), (DS, "imagenet"), S6,
     (0.7012586118785926, 0.13194533781012366, 1.2220231749398645), "5_good_sources/results_lesion_like_sources/gains.csv:2"),
    ("fish_species", "Table 8", (DS, "fish_species"), (DS, "imagenet"), S6,
     (0.7603856458063929, 0.33027934655805213, 1.2262016967722944), "5_good_sources/results_lesion_like_sources/gains.csv:4"),
    ("histo_cancer", "Table 8", (DS, "histo_cancer"), (DS, "imagenet"), S6,
     (-1.1958893762461595, -2.034129197000203, -0.3649217576179131), "5_good_sources/results_why_sources_transfer/gains.csv:5"),
    ("leaf_crop_vs_plants", "Appendix B", (DS, "leaf_disease_crop"), (DS, "plant_n1350"), S6,
     (-0.564304773854404, -1.2178885085152547, 0.07225858135630742), "5_good_sources/results_leaf_crop/gains.csv:10"),
    ("n43200", "Appendix B", (DS, "plant_n43200"), (DS, "plant_n5400"), S6,
     (-1.0416823548493601, -1.9697768493885444, -0.19768458959710497), "5_good_sources/results_source_size/gains.csv:27"),
    ("n43200_840steps", "Appendix B", (DS, "plant_n43200_840steps"), (DS, "plant_n5400"), S6,
     (-0.7395740688557109, -1.3748647004029704, -0.1232784909344435), "5_good_sources/results_source_size/gains.csv:31"),
    ("div8_div2", "Appendix B", (DS, "plant_div8"), (DS, "plant_div2"), S6,
     (0.40044680162539587, -0.20612676801161728, 1.0458388584011153), "5_good_sources/results_why_sources_transfer/gains.csv:31"),
    # Section 4.7 and Table 6 (Appendix D)
    ("rn50", "Table 6", ("rn50_sup", "plant"), ("rn50_sup", "imagenet"), S3,
     (-0.23123716628831717, -1.1987231898339208, 0.7103146809735226), "2_is_the_gain_real/results_credibility/external.csv:27"),
    ("rn50_dino", "Table 6", ("rn50_dino", "plant"), ("rn50_dino", "imagenet"), S3,
     (-0.5540582447149137, -1.4188592139361873, 0.35470086014694047), "2_is_the_gain_real/results_credibility/external.csv:91"),
    ("vits_sup", "Table 6", ("vits_sup", "plant"), ("vits_sup", "imagenet"), S3,
     (0.25786986171591725, -0.20792978912533713, 0.6592266297913554), "2_is_the_gain_real/results_credibility/external.csv:155"),
    ("clip", "Table 6", ("vitl_clip", "plant"), ("vitl_clip", "imagenet"), S6,
     (1.5044760991651254, 0.9514798701611182, 2.031984727701316), "7_stronger_networks/results_clip_monet_plants/gains.csv:2"),
    ("monet", "Table 6", ("vitl_monet", "plant"), ("vitl_monet", "imagenet"), S6,
     (0.752179227887865, -0.09264260634358037, 1.6602857453433923), "7_stronger_networks/results_clip_monet_plants/gains.csv:6"),
    ("panderm", "4.7, Table 6", ("vitl_panderm", "plant"), ("vitl_panderm", "imagenet"), S6,
     (0.4185838008375921, 0.2546721464765126, 0.586572629656117), "7_stronger_networks/results_panderm/gains.csv:6"),
    ("panderm_vs_pair", "4.7", ("vitl_panderm", "imagenet"), ("combo", "big"), S6,
     (1.3182159286254833, 0.3895032007892378, 2.190399465629563), "7_stronger_networks/results_panderm/gains.csv:2"),
    ("pair", "Table 6", ("combo", "big"), ("plain", "imagenet"), S6,
     (1.57748288706915, 0.7808174885579703, 2.4228725311895074), "7_stronger_networks/results_clip_monet_combined/gains.csv:2"),
    # Section 4.8
    ("skin", "4.8", (DS, "skin"), (DS, "imagenet"), S6,
     (1.6481385853324169, 0.9962583880770627, 2.265886173136452), "8_unlabeled_images/results_unlabeled_skin/gains.csv:2"),
    ("plants_vs_skin", "4.8", (DS, "plant_disease2"), (DS, "skin"), S6,
     (1.2572283589178448, 0.3066064272263696, 2.224582795973898), "8_unlabeled_images/results_unlabeled_skin/gains.csv:47"),
    ("skin_plant_vs_skin", "4.8", (DS, "skin_plant"), (DS, "skin"), S6,
     (0.29237130473921275, -0.02962897700455794, 0.619465708710552), "8_unlabeled_images/results_unlabeled_skin/gains.csv:7"),
    ("skin_plant_vs_plants", "4.8", (DS, "skin_plant"), (DS, "plant_disease2"), S6,
     (-0.9648570541786315, -1.8769014447237997, -0.06983128072211885), "8_unlabeled_images/results_unlabeled_skin/gains.csv:12"),
    ("skin_x20", "4.8", (DS, "skin_x20"), (DS, "imagenet"), S6,
     (6.667761619912984, 5.597546303228306, 7.7480938548455445), "8_unlabeled_images/results_longer_self_supervision/gains.csv:18"),
    ("plants_vs_skin_x20", "4.8", (DS, "plant_disease2"), (DS, "skin_x20"), S6,
     (-3.762394675662722, -4.900066609505262, -2.5877701298755933), "8_unlabeled_images/results_longer_self_supervision/gains.csv:6"),
]
# The new bootstrap is checked where a file already gives it: the classifier check (lesion_level/isic_intervals.csv,
# lo_new and hi_new) and the synthetic-lesion pair runs (15_pointing/results_pointing/gains.csv, its "bootstrap" rows).
NEW_REF = {"t3_plant": (0.9072509234666355, 2.9558144569624063), "t3_disease2": (1.6322204851682398, 4.250470930909609),
           "t3_species": (-0.48274111785793267, 1.1740520808823542), "t3_gray": (0.7666590877530723, 2.5159402238304605),
           "t3_blur": (0.5502069378001359, 2.3292918520908343), "t3_shuf": (-0.40405684951872006, 1.69293103236431),
           "t3_coil": (-0.30325342057648286, 1.5037260519930074), "t3_food": (-0.9672252949851671, 0.62862951490005),
           "pairs_synth": (2.2732241325339344, 4.909974438180016),
           "pairs_synth_plants": (-0.6607912308429583, 2.192315790151542)}
# Section 4.4's fine-tuned networks, one prediction per (start, split). ft_curve.csv printed only two decimals.
FT_ROWS = [(20, (1.93, -1.07, 5.11), "3_what_carries_the_gain/results_disease_directions_and_finetune_curve/ft_curve.csv:2"),
           (100, (-0.51, -2.99, 1.89), "3_what_carries_the_gain/results_disease_directions_and_finetune_curve/ft_curve.csv:3"),
           ("all", (-1.9610345629368993, -4.5922891590312185, 0.7059788074792994),
            "5_good_sources/results_abnormality_sources/full_ft_gains.csv:3")]
# Section 4.2: per-class recall changes (e2_almost_surely),
# archive/paper-v1/2_is_the_gain_real/results_credibility/almost_surely_classes.csv
CLASS_OLD = {("plant", "MEL"): (1.45906432748538, 0.5938027940220922, 2.340164067576348),
             ("plant", "BCC"): (3.815412186379928, 2.009214456391876, 5.714023297491039),
             ("plant", "AKIEC"): (0.1847545219638245, -1.6939599483204133, 2.060755813953488),
             ("plant", "DF"): (0.3977272727272727, -1.5431186868686868, 2.3552714646464614),
             ("plant", "VASC"): (4.473015873015872, 1.0060317460317458, 8.515119047619041),
             ("food", "MEL"): (-1.6075373619233266, -2.7045321637426905, -0.4714018843404809)}


# The log's predictions (Appendix A, "Held") that held on the ISIC 2018 test set by an interval over images, rechecked
# by lesion. These are the comparisons not in ROWS, with the result their files printed.
PRED_ROWS = [
    ("swap_binary_species", "log 3", (DV2B, "plant_disease2"), (DV2B, "plant_species"), S6,
     (2.473660816571249, 1.4795847066157526, 3.4295765724916314), "3_what_carries_the_gain/results_label_swaps_dinov2/gains.csv:10"),
    ("visa_vs_object", "log 5", (DS, "visa_defect"), (DS, "visa_object"), S6,
     (0.9595014061678443, 0.3291977348976636, 1.545836423840386), "5_good_sources/results_abnormality_sources/gains.csv:21"),
    ("pool_abnormal_identity", "log 5", (DS, "pool_abnormal"), (DS, "pool_identity"), S6,
     (1.5810732202716302, 0.41376994423300084, 2.717692837956529), "5_good_sources/results_why_sources_transfer/gains.csv:37"),
    ("leaf_disease_species", "log 5", (DS, "leaf_disease"), (DS, "leaf_species"), S6,
     (0.6831224644980377, 0.04369496846935688, 1.262048972196593), "5_good_sources/results_second_leaf_dataset/gains.csv:10"),
    ("leaf_crop_uncropped", "log 5", (DS, "leaf_disease_crop"), (DS, "leaf_disease"), S6,
     (1.6890050425002752, 1.2548941564975205, 2.172681370590838), "5_good_sources/results_leaf_crop/gains.csv:8"),
    ("visa_crop_uncropped", "log 5", (DS, "visa_defect_crop"), (DS, "visa_defect"), S6,
     (0.8197446388144033, 0.3436916287801931, 1.3318297085173165), "5_good_sources/results_defect_crop/gains.csv:8"),
    ("synth_food_vs_food", "log 5", (DS, "synth_food"), (DS, "food"), S6,
     (1.0298295497548837, 0.16431944333885143, 1.8694251430292401), "5_good_sources/results_synthetic_defects/gains.csv:2"),
    ("synth_noise", "log 5", (DS, "synth_noise"), (DS, "imagenet"), S6,
     (2.9090931350686566, 2.1354611337007543, 3.7064703512113377), "5_good_sources/results_synthetic_defects/gains.csv:10"),
    ("pair_vs_clip_plant", "log 7", ("combo", "big"), ("vitl_clip", "plant"), S6,
     (1.752216473445033, 0.9119980764300064, 2.6369260914023394), "7_stronger_networks/results_combining_features/gains.csv:10"),
    ("panderm_38_species", "log 7", ("vitl_panderm", "plant"), ("vitl_panderm", "plant_species"), S6,
     (0.47128055566349764, 0.30943879001466157, 0.6348549565291193),
     "7_stronger_networks/results_plant_differences_at_higher_accuracy/gains.csv:2"),
    ("panderm_binary_species", "log 7", ("vitl_panderm", "plant_disease2"), ("vitl_panderm", "plant_species"), S6,
     (0.3525517954527267, 0.17281639440436303, 0.5246247573572298),
     "7_stronger_networks/results_plant_differences_at_higher_accuracy/gains.csv:6"),
    ("skin_x20_vs_840", "log 8", (DS, "skin_x20"), (DS, "skin"), S6,
     (5.019623034580567, 4.049355185893394, 5.9961600298101345), "8_unlabeled_images/results_longer_self_supervision/gains.csv:2"),
    ("standin_vs_all", "log 9", ("s37", "standin"), ("s37", "imagenet_all"), S6,
     (2.060755194736039, 1.308975077252298, 2.839584962287047), "9_reweighting/results_linear_stand_in/gains.csv:13"),
]
# The fine-tuned ones (e7_plant_differences_at_higher_accuracy, k = 20): network, (mode, family) minus (mode, family)
FT_PRED_ROWS = [("ft_d2_dinov2b", "vitb_dinov2", ("ft", "imagenet"), ("frozen", "imagenet"),
                 (3.8720692754575667, 1.9568579666753703, 5.763204257450109)),
                ("ft_d2_panderm", "vitl_panderm", ("ft", "imagenet"), ("frozen", "imagenet"),
                 (1.320304458864484, 0.2705088352842245, 2.4815130455494288)),
                ("ft_d3_dinov2b", "vitb_dinov2", ("ft", "plant"), ("ft", "plant_species"),
                 (2.9513343914724164, 0.34756131541601076, 5.5821451840858805))]
FT_PRED_FILE = "7_stronger_networks/results_plant_differences_at_higher_accuracy/ft_gains.csv"
# Each held prediction: log row, its name in its plan, what it says, and the comparisons whose intervals must all be
# above zero (the plan's rule). Point-estimate parts, like P1a's two-thirds share, don't depend on the resampling.
PREDICTIONS = [
    (3, "L1", "DINOv2 ViT-B: 38 classes beat Food-101", ["dinov2b_38_food"]),
    (3, "L2", "DINOv2 ViT-B: 38 classes beat species only", ["dinov2b_38_species"]),
    (3, "L3", "DINOv2 ViT-B: healthy vs diseased beats species only", ["swap_binary_species"]),
    (5, "H1", "VisA defects beat ImageNet and the object labels", ["visa", "visa_vs_object"]),
    (5, "B2a", "pooled abnormality labels beat pooled identity labels", ["pool_abnormal_identity"]),
    (5, "F1", "diseased fish beat ImageNet", ["fish_disease"]),
    (5, "C1", "painted blotches beat ImageNet", ["coil_blotch"]),
    (5, "L1", "second leaf dataset beats ImageNet", ["leaf"]),
    (5, "L2", "second leaf dataset: disease labels beat species labels", ["leaf_disease_species"]),
    (5, "P1", "cropped leaves beat uncropped", ["leaf_crop_uncropped"]),
    (5, "P1", "cropped VisA beats uncropped", ["visa_crop_uncropped"]),
    (5, "S1", "synthetic defects on Food-101 photos beat the dish labels", ["synth_food_vs_food"]),
    (5, "S2", "synthetic defects on procedural images beat ImageNet", ["synth_noise"]),
    (7, "R1", "PlantVillage adds to CLIP ViT-L", ["clip"]),
    (7, "M3", "the plant-trained CLIP ViT-L + MONET pair beats plant-trained CLIP ViT-L", ["pair_vs_clip_plant"]),
    (7, "K1", "plant training adds to the CLIP ViT-L + MONET pair", ["pair"]),
    (7, "F1", "PanDerm as it comes beats the plant-trained pair", ["panderm_vs_pair"]),
    (7, "F2", "PlantVillage improves PanDerm", ["panderm"]),
    (7, "D1", "PanDerm: 38 classes and healthy vs diseased each beat species only",
     ["panderm_38_species", "panderm_binary_species"]),
    (7, "D2", "fine-tuning raises DINOv2 ViT-B and PanDerm as they come", ["ft_d2_dinov2b", "ft_d2_panderm"]),
    (7, "D3", "DINOv2 ViT-B fine-tuned: 38 classes still beat species only", ["ft_d3_dinov2b"]),
    (8, "U1", "unlabeled skin beats ImageNet", ["skin"]),
    (8, "T1", "16,800 steps of self-supervision beat 840", ["skin_x20_vs_840"]),
    (9, "P1a", "the stand-in's gain is above zero (and at least two-thirds of the plant gain)", ["standin"]),
    (9, "P1c", "the stand-in beats ImageNet's all-layer readout", ["standin_vs_all"]),
]


class Correct(dict):
    """ISIC correctness, (network, condition) -> {(split, k): draws x test images, correct or not}, loaded on first
    use. It comes from S4.external's "best" predictions, or from the files of the runs that refit or combined
    features."""

    def __missing__(self, key):
        b, c = key
        if b == "combo":            # the plant-trained CLIP ViT-L + MONET pair (the feature-combination test)
            Z = np.load(P.ROOT / "pilot" / "out_s24" / "combo_isic_test.npz")
            s = c.rsplit("_s", 1)[1]
            v = {(sp, k): Z[f"big|{s}|{sp}|{k}"] for sp in S1.SPLITS for k in S1.KS}
        elif b == "plain":          # the same pair as it comes
            Z = np.load(P.ROOT / "pilot" / "out_s25" / "plain_isic_test.npz")
            v = {(sp, k): Z[f"{sp}|{k}"] for sp in S1.SPLITS for k in S1.KS}
        elif b == "s37":            # the linear stand-in's own refits
            v = standin()[key]
        else:
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            v = {(sp, k): E[f"best|{sp}|{k}"] == YE[None] for sp in S1.SPLITS for k in S1.KS}
        assert all(x.shape == (S1.REPEATS, len(YE)) for x in v.values()), key
        self[key] = v
        return v


def standin(cache={}):
    """The linear stand-in's correctness on ISIC, {("s37", name): {(split, k): array}} (e9_linear_stand_in.merged)."""
    if not cache:
        import e9_linear_stand_in as E9
        cache.update(E9.merged()[E9.TESTS["isic_test"]])
    return cache


def boots(seeds, cache={}):
    """The old bootstrap (images, resampled separately for each shot set) and the new one (lesions, shared)."""
    key = tuple(seeds)
    if key not in cache:
        cache[key] = (S4._boot_ext(len(YE), YE, list(seeds)),
                      E10.Boot40({sp: YE for sp in S1.SPLITS}, {sp: UNITS for sp in S1.SPLITS}, 7, list(seeds),
                                 shared=True))
    return cache[key]


def ft_curve():
    """Section 4.4's fine-tuned networks, the plant start minus the ImageNet start after fine-tuning on 20 or 100 labels
    per class or on all labels (as in e4_finetune_curve.summarize and e4_full_finetune.summarize)."""
    import e4_full_finetune as F
    import e4_finetune_curve as FC
    rows = []
    for budget, ref, src in FT_ROWS:
        path = ((lambda init, sp: F.OUT / "runs" / f"{init}__sp{sp}.npz") if budget == "all" else
                (lambda init, sp, b=budget: FC.OUT / "runs" / f"{b}__{init}__sp{sp}.npz"))
        R = {(init, sp): np.load(path(init, sp))["isic_pred"] for init in F.INITS for sp in S1.SPLITS}
        diff = lambda t, sp: ((R[f"{F.SOURCE}_s{t}", sp] == YE).astype(float)
                              - (R["imagenet", sp] == YE).astype(float))
        old_b, new_b = boots(F.SOURCE_SEEDS)
        (g, olo, ohi, _), (_, lo, hi, cells) = old_b.gain(diff), new_b.gain(diff)
        rows.append(dict(id=f"ft_{budget}", where="4.4", comparison=f"fine-tuned on {budget} labels per class: "
                         "plant_disease2 start - imagenet start", seeds=len(F.SOURCE_SEEDS), gain=100 * g,
                         old_lo=100 * olo, old_hi=100 * ohi, lo=100 * lo, hi=100 * hi,
                         cells_pos=int(sum(x > 0 for x in cells)), cells=len(cells), ref_gain=ref[0], ref_lo=ref[1],
                         ref_hi=ref[2], ref_file=src))
    return rows


def ft_predictions():
    """The fine-tuned comparisons behind D2 and D3, from e7_plant_differences_at_higher_accuracy's own runs."""
    import e7_plant_differences_at_higher_accuracy as PD
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    old_b, new_b = boots(PD.FT_SEEDS)
    rows, cache = [], {}
    for rid, b, a, c0, ref in FT_PRED_ROWS:
        if b not in cache:
            cache[b] = PD.ft_correct(b, yte, YE)
        C = cache[b]
        get = lambda x, t, sp: C["ISIC 2018 test", x[0], PD.cond(x[1], t)][sp].mean(0).astype(float)
        diff = lambda t, sp: get(a, t, sp) - get(c0, t, sp)
        (g_, olo, ohi, _), (_, lo, hi, cells) = old_b.gain(diff), new_b.gain(diff)
        rows.append(dict(id=rid, where="log 7", comparison=f"{b}: {a[1]} {a[0]} - {c0[1]} {c0[0]}",
                         seeds=len(PD.FT_SEEDS), gain=100 * g_, old_lo=100 * olo, old_hi=100 * ohi, lo=100 * lo,
                         hi=100 * hi, cells_pos=int(sum(x > 0 for x in cells)), cells=len(cells), ref_gain=ref[0],
                         ref_lo=ref[1], ref_hi=ref[2], ref_file=FT_PRED_FILE))
    return rows


def classes(C):
    """Section 4.2's per-class recall changes on DINO ViT-S, source minus ImageNet, computed as in
    e2_almost_surely.image_level. D[t, i] is the change of test image i for seed t, averaged over splits, k and draws.
    The old interval resamples seeds and the class's images, with its random stream reproduced. The new one resamples
    seeds and the class's lesions."""
    rows = []
    for src in ["plant", "food"]:
        D = np.array([np.mean([np.mean([C[DS, f"{src}_s{t}"][sp, k].mean(0) - C[DS, "imagenet"][sp, k].mean(0)
                                        for k in S1.KS], 0) for sp in S1.SPLITS], 0) for t in S6])
        rng_old, rng_new = np.random.RandomState(0), np.random.RandomState(0)
        for c, name in enumerate(S4.HAM_CLASSES):
            m = YE == c
            Dc = D[:, m]
            old = [Dc[rng_old.randint(0, len(S6), len(S6))][:, rng_old.randint(0, Dc.shape[1], Dc.shape[1])].mean()
                   for _ in range(N_BOOT)]
            u = pd.factorize(UNITS[m])[0]
            nu = u.max() + 1
            new = []
            for _ in range(N_BOOT):
                sd = rng_new.randint(0, len(S6), len(S6))
                w = np.bincount(rng_new.randint(0, nu, nu), minlength=nu)[u].astype(float)
                new.append(float((Dc[sd].mean(0) * w).sum() / w.sum()))
            ref = CLASS_OLD.get((src, name), (np.nan,) * 3)
            rows.append(dict(source=src, cls=name, images=int(m.sum()), lesions=int(nu), change=100 * Dc.mean(),
                             old_lo=100 * np.percentile(old, 2.5), old_hi=100 * np.percentile(old, 97.5),
                             lo=100 * np.percentile(new, 2.5), hi=100 * np.percentile(new, 97.5), ref_change=ref[0],
                             ref_lo=ref[1], ref_hi=ref[2]))
    return rows


def run():
    global YE, UNITS
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    YE = S4.load_isic("isic_test")[0]["y"].values
    UNITS, unit_text = E10.isic_units()
    assert UNITS.max() + 1 == 1223, unit_text
    C = Correct()
    rows = []
    for rid, where, a, b, seeds, ref, src in ROWS + PRED_ROWS:
        old_b, new_b = boots(seeds)
        old, new = S22._cmp(old_b, C, a, b, S1.KS), S22._cmp(new_b, C, a, b, S1.KS)
        pos, n = (int(x) for x in new["cells"].split("/"))
        rows.append(dict(id=rid, where=where, comparison=f"{a[0]}: {a[1]} - {b[1]}", seeds=len(seeds),
                         gain=new["gain"], old_lo=old["lo"], old_hi=old["hi"], lo=new["lo"], hi=new["hi"],
                         cells_pos=pos, cells=n, ref_gain=ref[0], ref_lo=ref[1], ref_hi=ref[2], ref_file=src))
        print(f"{rid}: {new['gain']:+.3f} [{new['lo']:+.3f}, {new['hi']:+.3f}] (old [{old['lo']:+.3f}, {old['hi']:+.3f}])",
              flush=True)
    rows += ft_curve() + ft_predictions()
    I = pd.DataFrame(rows)
    I["ratio"] = (I.hi - I.lo) / (I.old_hi - I.old_lo)
    I["excludes_zero"] = (I.lo > 0) | (I.hi < 0)
    I["old_excluded_zero"] = (I.old_lo > 0) | (I.old_hi < 0)
    # check that the point estimate and the old interval reproduce what the row's file printed (to its precision)
    tol = I.ref_file.str.contains("two decimals|ft_curve").map({True: 0.006, False: 1e-6})
    I["gain_ok"] = (I.gain - I.ref_gain).abs() <= tol
    I["old_ok"] = I.ref_lo.isna() | (((I.old_lo - I.ref_lo).abs() <= tol) & ((I.old_hi - I.ref_hi).abs() <= tol))
    I["new_ok"] = [abs(r.lo - NEW_REF[r.id][0]) <= 1e-6 and abs(r.hi - NEW_REF[r.id][1]) <= 1e-6
                   if r.id in NEW_REF else np.nan for r in I.itertuples()]
    I.to_csv(OUT / "intervals.csv", index=False)
    J = I.set_index("id")
    Q = pd.DataFrame([dict(log_row=r, rule=rule, prediction=text, comparisons=" & ".join(ids),
                           held_by_image=bool((J.loc[ids, "old_lo"] > 0).all()),
                           holds_by_lesion=bool((J.loc[ids, "lo"] > 0).all()),
                           lowest_lo=float(J.loc[ids, "lo"].min())) for r, rule, text, ids in PREDICTIONS])
    Q.to_csv(OUT / "predictions.csv", index=False)
    K = pd.DataFrame(classes(C))
    K["change_ok"] = K.ref_change.isna() | ((K.change - K.ref_change).abs() <= 1e-6)
    K["old_ok"] = K.ref_lo.isna() | (((K.old_lo - K.ref_lo).abs() <= 1e-6) & ((K.old_hi - K.ref_hi).abs() <= 1e-6))
    K.to_csv(OUT / "classes.csv", index=False)
    fmt = lambda g, lo, hi: f"{g:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    lines = ["Leaves to Lesions -- the paper's ISIC 2018 test intervals by lesion (pilot/17_lesion_intervals).",
             f"Units: {unit_text}. Bootstrap: E10.Boot40, one resample of the lesions shared by the five shot sets, "
             f"{len(S1.SPLITS)} shot sets, seeds as listed; old: S4._boot_ext.", "",
             "Checks: every point estimate and old interval reproduces its file: "
             f"{bool(I.gain_ok.all() and I.old_ok.all())} (rows failing: {list(I.id[~(I.gain_ok & I.old_ok)])}); "
             f"the new bootstrap reproduces the files that already had it: {bool(I.new_ok.dropna().astype(bool).all())} "
             f"({int(I.new_ok.notna().sum())} rows); "
             f"per-class: {bool(K.change_ok.all() and K.old_ok.all())}.",
             "Significance changes (old excluded zero, new does not, or the reverse): "
             f"{list(I.id[I.excludes_zero != I.old_excluded_zero])}.",
             f"Median width ratio, new over old: {I.ratio.median():.2f}.", ""]
    lines += [f"{r.id:22s} {r.where:12s} {fmt(r.gain, r.lo, r.hi):24s} old {fmt(r.gain, r.old_lo, r.old_hi):24s} "
              f"{r.cells_pos}/{r.cells}  {r.comparison}" for r in I.itertuples()]
    lines += ["", f"The log's held ISIC predictions ({len(Q)}): every one held by image: {bool(Q.held_by_image.all())}; "
              "no longer held by lesion: "
              f"{[f'row {r.log_row} {r.rule}' for r in Q.itertuples() if not r.holds_by_lesion]}."]
    lines += [f"row {r.log_row} {r.rule:4s} {'holds' if r.holds_by_lesion else 'FAILS'} by lesion (lowest lower bound "
              f"{r.lowest_lo:+.2f})  {r.prediction}" for r in Q.itertuples()]
    lines += ["", "Per-class recall change on ISIC, DINO ViT-S (source minus ImageNet, 6 seeds):"]
    lines += [f"{r.source:6s} {r.cls:6s} {r.images:4d} images {r.lesions:4d} lesions  {fmt(r.change, r.lo, r.hi):24s} "
              f"old {fmt(r.change, r.old_lo, r.old_hi)}" for r in K.itertuples()]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    (OUT / "manifests").mkdir(exist_ok=True)
    json.dump(dict(step="run", code_version=E10.code_version(),
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), n_boot=N_BOOT,
                   python=platform.python_version(), numpy=np.__version__, host=platform.node(),
                   slurm_job=os.environ.get("SLURM_JOB_ID"), minutes=round((time.time() - t0) / 60, 1),
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(OUT / "manifests" / "run.json", "w"), indent=1)


if __name__ == "__main__":
    run()
