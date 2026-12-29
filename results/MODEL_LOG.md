# Every model tried

Written by `src/experiment.py report` from `validation_log.csv`. Validation users only: these are not final results.
Scores are per-user PR-AUC, the mean of 5 rounds, seed 0, unless the column says something else.

## Scores

| Model | all | after_tool | after_no_tool | first_50 | 50_to_200 | 200_to_1000 | over_1000 | F1 | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| mean gru+trees tuned | 0.847 | 0.661 | 0.958 | 0.781 | 0.802 | 0.826 | 0.837 | 0.734 | 0.883 |
| early trees_no_record | 0.844 | 0.660 | 0.953 | 0.805 | 0.797 | 0.823 | 0.837 | 0.731 | 0.882 |
| mean gru+trees | 0.844 | 0.659 | 0.954 | 0.777 | 0.797 | 0.823 | 0.837 | 0.732 | 0.882 |
| mean lstm+trees | 0.844 | 0.660 | 0.953 | 0.776 | 0.802 | 0.824 | 0.837 | 0.732 | 0.882 |
| mean gru+trees+tcn | 0.844 | 0.656 | 0.959 | 0.773 | 0.796 | 0.823 | 0.834 | 0.729 | 0.882 |
| mean gru+trees+lstm | 0.844 | 0.658 | 0.956 | 0.777 | 0.800 | 0.823 | 0.836 | 0.732 | 0.882 |
| early mean no record | 0.843 | 0.658 | 0.953 | 0.784 | 0.797 | 0.823 | 0.837 | 0.731 | 0.882 |
| mean tcn+trees | 0.843 | 0.655 | 0.955 | 0.774 | 0.796 | 0.822 | 0.834 | 0.729 | 0.882 |
| early trees_plus_no_record | 0.842 | 0.657 | 0.953 | 0.795 | 0.797 | 0.823 | 0.837 | 0.731 | 0.882 |
| tie gru,trees by lstm | 0.841 | 0.653 | 0.954 | 0.776 | 0.794 | 0.821 | 0.834 | 0.732 | 0.882 |
| mean gru+trees+transformer | 0.841 | 0.652 | 0.956 | 0.767 | 0.793 | 0.824 | 0.833 | 0.726 | 0.881 |
| tie gru,trees by transformer | 0.841 | 0.651 | 0.954 | 0.777 | 0.795 | 0.820 | 0.833 | 0.728 | 0.881 |
| tie gru,trees by tcn | 0.841 | 0.652 | 0.954 | 0.777 | 0.795 | 0.821 | 0.833 | 0.729 | 0.881 |
| mean gru+trees tuned, old inputs | 0.840 | 0.654 | 0.955 | 0.772 | 0.793 | 0.814 | 0.833 | 0.720 | 0.880 |
| trees_plus_tuned | 0.840 | 0.652 | 0.951 | 0.783 | 0.796 | 0.820 | 0.831 | 0.735 | 0.881 |
| gru_plus_tuned | 0.839 | 0.641 | 0.961 | 0.766 | 0.790 | 0.819 | 0.829 | 0.732 | 0.881 |
| mean gru+lstm | 0.838 | 0.645 | 0.957 | 0.767 | 0.795 | 0.820 | 0.829 | 0.731 | 0.881 |
| mean transformer+trees | 0.838 | 0.648 | 0.950 | 0.765 | 0.789 | 0.823 | 0.830 | 0.724 | 0.881 |
| lstm_plus | 0.838 | 0.646 | 0.956 | 0.767 | 0.800 | 0.821 | 0.827 | 0.728 | 0.881 |
| gru_plus | 0.838 | 0.641 | 0.960 | 0.768 | 0.791 | 0.818 | 0.828 | 0.731 | 0.881 |
| trees_plus | 0.837 | 0.650 | 0.945 | 0.782 | 0.790 | 0.817 | 0.831 | 0.734 | 0.881 |
| tcn_plus | 0.834 | 0.632 | 0.960 | 0.761 | 0.789 | 0.817 | 0.821 | 0.723 | 0.879 |
| gru_tuned | 0.832 | 0.638 | 0.954 | 0.766 | 0.791 | 0.806 | 0.822 | 0.722 | 0.880 |
| trees_tuned | 0.830 | 0.633 | 0.947 | 0.796 | 0.771 | 0.808 | 0.822 | 0.722 | 0.877 |
| trees_with_summary | 0.829 | 0.634 | 0.947 | 0.804 | 0.776 | 0.805 | 0.821 | 0.722 | 0.878 |
| 5 trees + user | 0.829 | 0.632 | 0.945 | 0.797 | 0.771 | 0.806 | 0.822 | 0.723 | 0.877 |
| trees | 0.829 | 0.632 | 0.945 | 0.797 | 0.771 | 0.806 | 0.822 | 0.723 | 0.877 |
| lstm | 0.828 | 0.634 | 0.951 | 0.768 | 0.780 | 0.806 | 0.817 | 0.712 | 0.878 |
| gru | 0.828 | 0.630 | 0.952 | 0.761 | 0.784 | 0.804 | 0.818 | 0.720 | 0.879 |
| gru_no_memory_plus | 0.828 | 0.627 | 0.952 | 0.768 | 0.785 | 0.816 | 0.814 | 0.721 | 0.878 |
| mean gru+trees no record | 0.828 | 0.631 | 0.952 | 0.784 | 0.780 | 0.803 | 0.815 | 0.691 | 0.874 |
| transformer_plus | 0.823 | 0.613 | 0.951 | 0.749 | 0.775 | 0.813 | 0.812 | 0.713 | 0.876 |
| trees_plus_no_record | 0.819 | 0.616 | 0.949 | 0.795 | 0.774 | 0.796 | 0.805 | 0.691 | 0.870 |
| 3 trees | 0.817 | 0.609 | 0.955 | 0.805 | 0.769 | 0.799 | 0.800 | 0.692 | 0.869 |
| trees_no_record | 0.817 | 0.609 | 0.955 | 0.805 | 0.769 | 0.799 | 0.800 | 0.692 | 0.869 |
| gru_no_record | 0.815 | 0.607 | 0.947 | 0.767 | 0.768 | 0.788 | 0.801 | 0.696 | 0.873 |
| gru_plus_no_record | 0.814 | 0.603 | 0.953 | 0.762 | 0.764 | 0.793 | 0.802 | 0.699 | 0.873 |
| gru_no_memory | 0.812 | 0.606 | 0.941 | 0.763 | 0.767 | 0.799 | 0.798 | 0.692 | 0.874 |
| 2 tool table | 0.701 | 0.437 | 0.934 | 0.689 | 0.674 | 0.694 | 0.685 | 0.660 | 0.869 |
| 7 local trees | 0.694 | 0.433 | 0.949 | 0.365 | 0.511 | 0.695 | 0.769 | 0.673 | 0.851 |
| 0 tool or not | 0.546 | 0.200 | 0.934 | 0.518 | 0.490 | 0.540 | 0.569 | 0.592 | 0.851 |
| 1 local table | 0.514 | 0.298 | 0.925 | 0.300 | 0.261 | 0.454 | 0.687 | 0.581 | 0.840 |

## Keep or kill

| Model | Decision | Rival | Why |
|---|---|---|---|
| mean gru+trees tuned | KILL | mean gru+trees | all: +0.0026 (needs more than 0.0041), better in 3 of 5 rounds (needs 4) |
| early trees_no_record | KILL | mean gru+trees | first_50: +0.0274 (needs more than 0.0106), better in 2 of 5 rounds (needs 4) |
| mean gru+trees | KEEP | gru_plus | all: +0.0064 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| mean lstm+trees | KEEP | lstm_plus | all: +0.0062 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| mean gru+trees+tcn | KEEP | gru_plus | all: +0.0062 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| mean gru+trees+lstm | KEEP | lstm_plus | all: +0.0059 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| early mean no record | KILL | mean gru+trees | first_50: +0.0072 (needs more than 0.0106), better in 3 of 5 rounds (needs 4) |
| mean tcn+trees | KEEP | trees_plus | all: +0.0058 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| early trees_plus_no_record | KILL | mean gru+trees | first_50: +0.0179 (needs more than 0.0106), better in 3 of 5 rounds (needs 4) |
| tie gru,trees by lstm | KILL | lstm_plus | all: +0.0035 (needs more than 0.0041), better in 4 of 5 rounds (needs 4) |
| mean gru+trees+transformer | KILL | gru_plus | all: +0.0035 (needs more than 0.0041), better in 4 of 5 rounds (needs 4) |
| tie gru,trees by transformer | KILL | gru_plus | all: +0.0035 (needs more than 0.0041), better in 4 of 5 rounds (needs 4) |
| tie gru,trees by tcn | KILL | gru_plus | all: +0.0031 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| mean gru+trees tuned, old inputs | KEEP | gru_tuned | all: +0.0088 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| trees_plus_tuned | KILL | trees_plus | all: +0.0028 (needs more than 0.0041), better in 3 of 5 rounds (needs 4) |
| gru_plus_tuned | KILL | gru_plus | all: +0.0009 (needs more than 0.0041), better in 1 of 5 rounds (needs 4) |
| mean gru+lstm | KILL | lstm_plus | all: +0.0007 (needs more than 0.0041), better in 2 of 5 rounds (needs 4) |
| mean transformer+trees | KILL | trees_plus | all: +0.0011 (needs more than 0.0041), better in 4 of 5 rounds (needs 4) |
| lstm_plus | KILL | gru_plus | all: +0.0001 (needs more than 0.0041), better in 3 of 5 rounds (needs 4) |
| gru_plus | KEEP | gru | all: +0.0095 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| trees_plus | KEEP | trees | all: +0.0079 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| tcn_plus | KILL | gru_plus | all: -0.0041 (needs more than 0.0041), better in 1 of 5 rounds (needs 4) |
| gru_tuned | KILL | gru | all: +0.0034 (needs more than 0.0041), better in 2 of 5 rounds (needs 4) |
| trees_tuned | KILL | trees | all: +0.0011 (needs more than 0.0041), better in 1 of 5 rounds (needs 4) |
| trees_with_summary | KILL | trees | all: +0.0004 (needs more than 0.0041), better in 4 of 5 rounds (needs 4) |
| 5 trees + user | reference | - | always reported |
| trees | reference | - | always reported |
| lstm | KILL | gru | all: +0.0003 (needs more than 0.0041), better in 2 of 5 rounds (needs 4) |
| gru | reference | - | always reported |
| gru_no_memory_plus | KILL | gru_plus | all: -0.0099 (needs more than 0.0041), better in 0 of 5 rounds (needs 4) |
| mean gru+trees no record | KEEP | trees_plus_no_record | all: +0.0088 (needs more than 0.0041), better in 5 of 5 rounds (needs 4) |
| transformer_plus | KILL | gru_plus | all: -0.0148 (needs more than 0.0041), better in 0 of 5 rounds (needs 4) |
| trees_plus_no_record | KILL | trees_plus | all: -0.0177 (needs more than 0.0041), better in 0 of 5 rounds (needs 4) |
| 3 trees | reference | - | always reported |
| trees_no_record | KILL | trees | all: -0.0122 (needs more than 0.0041), better in 1 of 5 rounds (needs 4) |
| gru_no_record | KILL | gru | all: -0.0132 (needs more than 0.0041), better in 1 of 5 rounds (needs 4) |
| gru_plus_no_record | KILL | gru_plus | all: -0.0238 (needs more than 0.0041), better in 0 of 5 rounds (needs 4) |
| gru_no_memory | KILL | gru | all: -0.0156 (needs more than 0.0041), better in 0 of 5 rounds (needs 4) |
| 2 tool table | reference | - | always reported |
| 7 local trees | reference | - | always reported |
| 0 tool or not | reference | - | always reported |
| 1 local table | reference | - | always reported |

## Best at each part

A killed model that leads here may fill a gap in a combination.

| Part | Best three |
|---|---|
| all | mean gru+trees tuned 0.847 (kill), early trees_no_record 0.844 (kill), mean gru+trees 0.844 (keep) |
| after_tool | mean gru+trees tuned 0.661 (kill), mean lstm+trees 0.660 (keep), early trees_no_record 0.660 (kill) |
| after_no_tool | gru_plus_tuned 0.961 (kill), gru_plus 0.960 (keep), tcn_plus 0.960 (kill) |
| first_50 | 3 trees 0.805 (reference), trees_no_record 0.805 (kill), early trees_no_record 0.805 (kill) |
| 50_to_200 | mean gru+trees tuned 0.802 (kill), mean lstm+trees 0.802 (keep), mean gru+trees+lstm 0.800 (keep) |
| 200_to_1000 | mean gru+trees tuned 0.826 (kill), mean gru+trees+transformer 0.824 (kill), mean lstm+trees 0.824 (keep) |
| over_1000 | mean gru+trees tuned 0.837 (kill), mean lstm+trees 0.837 (keep), mean gru+trees 0.837 (keep) |

## What each killed model still does better than its rival

Parts where it gains more than the noise bar (0.0041) in at least 4 of 5 rounds. Looking at many parts finds some by luck.

- **mean gru+trees tuned** (rival mean gru+trees): nothing
- **early trees_no_record** (rival mean gru+trees): nothing
- **early mean no record** (rival mean gru+trees): nothing
- **early trees_plus_no_record** (rival mean gru+trees): nothing
- **tie gru,trees by lstm** (rival lstm_plus): after_tool +0.008, first_50 +0.008, over_1000 +0.006
- **mean gru+trees+transformer** (rival gru_plus): after_tool +0.011, 200_to_1000 +0.007, over_1000 +0.005
- **tie gru,trees by transformer** (rival gru_plus): after_tool +0.010, first_50 +0.008, 50_to_200 +0.005, over_1000 +0.005
- **tie gru,trees by tcn** (rival gru_plus): after_tool +0.010, first_50 +0.008, 50_to_200 +0.004, over_1000 +0.006
- **trees_plus_tuned** (rival trees_plus): nothing
- **gru_plus_tuned** (rival gru_plus): nothing
- **mean gru+lstm** (rival lstm_plus): nothing
- **mean transformer+trees** (rival trees_plus): nothing
- **lstm_plus** (rival gru_plus): after_tool +0.005, 50_to_200 +0.010
- **tcn_plus** (rival gru_plus): nothing
- **gru_tuned** (rival gru): nothing
- **trees_tuned** (rival trees): nothing
- **trees_with_summary** (rival trees): first_50 +0.008, 50_to_200 +0.005
- **lstm** (rival gru): first_50 +0.008
- **gru_no_memory_plus** (rival gru_plus): nothing
- **transformer_plus** (rival gru_plus): nothing
- **trees_plus_no_record** (rival trees_plus): nothing
- **trees_no_record** (rival trees): after_no_tool +0.010, first_50 +0.008
- **gru_no_record** (rival gru): nothing
- **gru_plus_no_record** (rival gru_plus): nothing
- **gru_no_memory** (rival gru): nothing
