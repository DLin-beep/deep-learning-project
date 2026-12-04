# Method

We study whether training an ImageNet-pretrained network on a second, image-rich domain helps it learn a medical
target from only a few labels, and whether the visual properties that the two domains share can predict when it does.
Every experiment has the same two stages, since we want to separate what the source adds from what the network already
knows. We first continue training the network on a source, such as PlantVillage leaves, and then freeze it and fit a
small classifier on a few labeled images of a target, such as HAM10000 skin lesions. The transfer gain is the
difference in balanced accuracy between this network and the same network without the source stage, in percentage
points averaged over the numbers of labels, so a positive gain means that the source helped. This file describes how
we ran the study, and the paper reports what we found.

## Sources and source training

The main screen compares four sources, which are PlantVillage leaves, NCT-CRC-HE-100K histopathology tiles, DTD
textures and 38 classes of Food-101. We use the segmented version of PlantVillage so that the network learns from the
leaf and its lesions rather than the background, and we leave out DTD's freckled and veined classes, since they mostly
show skin or leaves. Plants and histopathology are both disease domains, one non-medical and one medical, while DTD has
many of the same dotted and blotchy patterns without any disease, and Food-101 offers close-up, fine-grained photos
with no disease in them at all.

We cut every source down to 5,400 images, the size of DTD, and train each one for 840 steps of 64 images with SGD
(learning rate 0.01, cosine schedule) and the same augmentation, using three seeds, so that only the images and labels
differ between sources. We also train on grayscale, blurred and tile-shuffled versions of PlantVillage, which take away
the color, the fine dots and the overall shape of the leaf, so that we can see which of these properties matter.

## Backbones and readouts

We run every condition on four backbones that were all pretrained on the same ImageNet-1k images, which are a
supervised ResNet-50, a supervised ViT-S/16, and the self-supervised DINO versions of both. ImageNet-trained CNNs lean
heavily on texture, so comparing the ResNet with the ViT, and supervised with self-supervised pretraining, helps us
tell the effect of the source apart from that of the model. Source training updates stages 3 and 4 of the ResNet-50
and the last 6 of the 12 ViT blocks, along with a new classification head.

For the few-shot tests, we read out pooled features after stages 2, 3 and 4 (or blocks 6, 9 and 12), their
concatenation, and, for the ViTs, the class token. We choose each condition's readout on a validation split and compare
it with the ImageNet network at that network's own best readout, because reading out a single fixed stage can make
transfer appear where there is none.

## Targets and few-shot evaluation

The screen has three targets, which are HAM10000 skin lesions, DDR retina images with five grades of diabetic
retinopathy, and ChestX-ray14 chest X-rays, for which we use the seven-class subset of BSCD-FSL, capped at 12,000
images. For each condition, we freeze the features and fit a multinomial logistic regression with an L2 penalty on k
labeled images per class, with k in {5, 20, 50}. We fix its regularization strength in advance (C = 0.1), since there
are too few examples to tune it at small k. We draw the labeled images 20 times for each k, because few-shot results
depend strongly on which images are drawn, and every condition and backbone gets the same draws. Related images, such
as several images of one lesion or of one patient, always stay in the same split, and each of our five splits has its
own test set. As a reference, we also fit a classifier on all labeled training images, and we fine-tune the whole
network on 3 of the 20 draws for k in {20, 50}, starting from the logistic regression.

Most HAM10000 lesions had been used in pilot experiments, so the official ISIC 2018 Task 3 test set serves as the
held-out test after the screen. It has 1,512 images of 1,223 lesions, none of which are among HAM10000's 7,470, and we
score it with the classifiers fitted on HAM10000 shots, using six seeds per source for DINO ViT-S. We never use it to
fit a classifier or to choose a setting.

## Metrics and statistics

Our main metric is balanced accuracy, which averages recall over classes, since about two-thirds of HAM10000's images
are nevi. The 95% confidence intervals come from a hierarchical bootstrap over seeds, splits and test images, with the
test images grouped by lesion or patient where we know them. Because all splits share the ISIC 2018 test set, each
bootstrap draw resamples its 1,223 lesions once for all of them. We count a gain as significant when its interval
excludes zero, and we do not correct the intervals for multiple comparisons, except where we mark a result as
Holm-corrected.

## Attribute distance

We measure shared visual properties without relying on the networks that we compare. For 1,500 images of each dataset,
we compute simple hand-crafted features, such as counts of blobs at several sizes (dots and specks), line and edge
filter responses (streaks and networks), texture histograms and color statistics. After standardizing each feature over
the screen's ten datasets, which are its seven sources and three targets, we define the attribute distance between two
datasets as the Fréchet distance between their feature distributions. We compute it both with and without the color
statistics, since chest X-rays are grayscale and would sit far from every source on color alone.

Overall image similarity is the Fréchet distance between the datasets' ImageNet features, as in Matsoukas et al. For
each backbone, we regress the gains of its 12 source-target pairs on both distances, with a separate intercept for each
target, and we test the attribute coefficient by shuffling the attribute distances among the sources within each
target. If shared properties mattered, DTD should help as much as plants or histopathology at the same distance, and
chest X-rays should gain the least.

## What carries the gain

Besides taking properties away from the leaves, we change the task while keeping the images. We label the same
PlantVillage images by species only, by the original 38 species-and-disease classes, or as healthy versus diseased,
and we do the same with other objects, such as VisA's manufactured products labeled by defect or by object type. Not
only do we compare tasks, but we also look inside the networks. We train linear probes on the frozen features for the
expert-labeled skin attributes of ISIC 2018 Task 2, such as globules and streaks, which correspond to plant cues, such
as dark specks and irregular margins. For DINO ViT-S, we erase these attribute directions with LEACE and compare the
drop in the gain with the drop from erasing the same number of random directions. We also crop sources and targets to
their objects, since how much of the frame the object fills could matter as much as what it shows.

Synthetic lesions test the task directly. Each one is a smoothed random polygon that covers 1 to 20% of the object,
which we Poisson-blend in from another image and shift in color, and we paste these lesions onto healthy PlantVillage
leaves and COIL-100 objects. We then train DINO ViT-S with the same recipe to score each lesioned image above its clean
copy, and we call the result a synthetic-pair start.

We also ask whether plant training adds new features or reweights the ones the network already has. We fit a linear
map from the ImageNet network's features to those of the plant-trained network on HAM10000 without labels, pass
ImageNet's ISIC features through this map, and measure how much of the plant network's gain the mapped features keep.

## Confirmatory and exploratory results

We planned the experiments one result at a time, choosing later ones by their results on ISIC, and from partway
through the study, we recorded our predictions before each run. Five headline claims were fixed before we tested them
on BCN20000, a dermoscopy dataset that we had not used until then, so these are the study's confirmatory results, while
everything else is exploratory.

## The benchmark

On the BSCD-FSL benchmark, we compare plain ImageNet DINO ViT-S/16 with a synthetic-pair start trained on 2,700
COIL-100 views alone, with six seeds, since PlantVillage is one of the benchmark's targets. Each target, which is ISIC,
ChestX, EuroSAT or CropDisease, has 600 5-way episodes with 15 queries per class, and both networks see the same
episodes. We adapt each network to each episode with a linear probe, LoRA (rank 16, alpha 16, on the query and value
projections of all 12 blocks) or full fine-tuning (the last 6 or all 12 blocks). LoRA and full fine-tuning also train
the final norm and a head that starts from the linear probe, using SGD (momentum 0.9, weight decay 1e-4, cosine
schedule, gradient clipping at 1) on support images that are cropped and flipped afresh at every step.

We chose every setting on plain alone and only on development domains, which were PAD-UFES-20 for ISIC and CUB and
Places for the other targets, so that no setting was tuned on a test target, and we fixed full fine-tuning at 5 shots
as the primary comparison before running any target. For REAP, we run the supervised stage of its released code with
16 random registers on miniImageNet's 64 training classes, starting from plain and from each seed of the
synthetic-pair start. We keep the last epoch rather than the checkpoint that is best on a target, and we run REAP's
frozen prototype test on 4,000 episodes per target and shot.

## Where each part lives in the code

| Part | Code |
|---|---|
| Image caches, backbones and readouts, features, grouped splits, few-shot heads, evaluation, the bootstrap and BSCD-FSL episodes | `common/` |
| The screen, with source training, few-shot evaluation and attribute distance | `archive/paper-v1/1_screen/e1_screen.py` |
| Transferability estimators such as LogME | `archive/paper-v1/1_screen/e1_transferability_estimators.py` |
| The held-out ISIC test, more seeds, the Holm correction and attribute probes | `archive/paper-v1/2_is_the_gain_real/` |
| The confirmatory test on BCN20000 | `archive/paper-v1/2_is_the_gain_real/e2_confirmatory_bcn20000.py` |
| Ablations, label swaps, LEACE erasure and cropping | `archive/paper-v1/3_what_carries_the_gain/` |
| Fine-tuning on the same shots and with more labels | `archive/paper-v1/4_fine_tuning/` |
| Other sources | `archive/paper-v1/5_good_sources/` |
| Other targets | `archive/paper-v1/6_other_targets/` |
| Larger networks | `archive/paper-v1/7_stronger_networks/` and `pilot/12_stronger_backbones/` |
| Self-supervision on unlabeled images | `archive/paper-v1/8_unlabeled_images/` |
| The label-free linear map | `archive/paper-v1/9_reweighting/e9_linear_stand_in.py` |
| Other few-shot classifiers | `pilot/10_classifiers/` |
| Synthetic lesions and synthetic-pair training | `pilot/15_pointing/` |
| The benchmark and REAP | `pilot/16_adaptation/` |
| ISIC intervals that resample lesions | `pilot/17_lesion_intervals/` |
| The paper's figures, drawn from the result tables | `figures/make_figures.py` |

The job scripts for each part are in `longleaf/`, and `DATA.md` lists the datasets, where the code gets them and where
they go.
