#!/bin/bash
# Copy the result tables of every experiment (summaries, csv, json; no features, predictions or checkpoints) from
# the cluster to a local clone. On the cluster each run writes to pilot/out_*, and locally its tables go to the
# matching results_* folder of its experiment, in archive/paper-v1/ for the paper's and in pilot/ for the later ones.
# Usage, from a local clone:  bash longleaf/fetch_results.sh user@host:/path/to/project
# (RSYNC_SSH="ssh -S socket" reuses an open login)
set -euo pipefail
SRC="${1:?usage: bash longleaf/fetch_results.sh user@host:/path/to/project}"
cd "$(dirname "$0")/.."
pairs="
  out_s1:archive/paper-v1/1_screen/results_screen
  out_s38:archive/paper-v1/1_screen/results_transferability_estimators
  out_s31:archive/paper-v1/2_is_the_gain_real/results_confirmatory_bcn20000
  out_s4:archive/paper-v1/2_is_the_gain_real/results_credibility
  out_s10:archive/paper-v1/2_is_the_gain_real/results_hide_what_hurts
  out_s9:archive/paper-v1/2_is_the_gain_real/results_keep_what_helps
  out_s5:archive/paper-v1/2_is_the_gain_real/results_robustness
  out_s6:archive/paper-v1/2_is_the_gain_real/results_second_dino
  out_s15:archive/paper-v1/3_what_carries_the_gain/results_disease_directions_and_finetune_curve
  out_s28:archive/paper-v1/3_what_carries_the_gain/results_label_swaps_dinov2
  out_s8:archive/paper-v1/3_what_carries_the_gain/results_lesion_crop
  out_s7:archive/paper-v1/3_what_carries_the_gain/results_where_it_looks
  out_s2:archive/paper-v1/4_fine_tuning/results_finetune_all
  out_ft:archive/paper-v1/4_fine_tuning/results_pilot_finetune
  out_s11:archive/paper-v1/5_good_sources/results_abnormality_sources
  out_s21:archive/paper-v1/5_good_sources/results_defect_crop
  out_s20:archive/paper-v1/5_good_sources/results_leaf_crop
  out_s18:archive/paper-v1/5_good_sources/results_lesion_like_sources
  out_s19:archive/paper-v1/5_good_sources/results_second_leaf_dataset
  out_s14:archive/paper-v1/5_good_sources/results_size_features
  out_s13:archive/paper-v1/5_good_sources/results_source_size
  out_s34:archive/paper-v1/5_good_sources/results_synthetic_defects
  out_s12:archive/paper-v1/5_good_sources/results_why_sources_transfer
  out_s16:archive/paper-v1/6_other_targets/results_other_lesion_targets
  out_s27:archive/paper-v1/6_other_targets/results_other_organs_stronger_networks
  out_s32:archive/paper-v1/6_other_targets/results_referable_retinopathy
  out_s33:archive/paper-v1/6_other_targets/results_task_by_domain
  out_s35:archive/paper-v1/6_other_targets/results_zero_label
  out_s25:archive/paper-v1/7_stronger_networks/results_clip_monet_combined
  out_s23:archive/paper-v1/7_stronger_networks/results_clip_monet_plants
  out_s24:archive/paper-v1/7_stronger_networks/results_combining_features
  out_s30:archive/paper-v1/7_stronger_networks/results_panderm
  out_s22:archive/paper-v1/7_stronger_networks/results_stronger_networks
  out_s39:archive/paper-v1/7_stronger_networks/results_plant_differences_at_higher_accuracy
  out_s29:archive/paper-v1/8_unlabeled_images/results_longer_self_supervision
  out_s36:archive/paper-v1/8_unlabeled_images/results_other_organs
  out_s26:archive/paper-v1/8_unlabeled_images/results_unlabeled_skin
  out_s37:archive/paper-v1/9_reweighting/results_linear_stand_in
  out_s40:pilot/10_classifiers/results_classifiers
  out_s42:pilot/12_stronger_backbones/results_backbones
  out_s45:pilot/15_pointing/results_pointing
  out_s46:pilot/16_adaptation/results_adaptation
  out_s47:pilot/17_lesion_intervals/results_lesion_intervals
"
for p in $pairs; do
  src=${p%%:*}; dst=${p#*:}
  extra=()
  # the adaptation test's image tables, REAP's image lists, the smoke tests
  [[ $src == out_s46 ]] && extra=(--exclude='data/' --exclude='reap/miniImagenet/' --exclude='reap/targets/' --exclude='quick/')
  rsync -a ${RSYNC_SSH:+-e "$RSYNC_SSH"} --prune-empty-dirs --exclude='cache/' --exclude='*.tmp.*' ${extra[@]+"${extra[@]}"} \
    --include='*/' --include='*.txt' --include='*.csv' --include='*.json' --exclude='*' \
    "$SRC/pilot/$src/" "$dst/" || echo "($src: nothing yet)"
done
find archive/paper-v1/[0-9]*_*/results_* pilot/[0-9]*_*/results_* -type f \( -name '*.txt' -o -name '*.csv' -o -name '*.json' \) | wc -l | xargs echo "result files:"
