from argparse import ArgumentParser
from mindspeed.features_manager.feature import MindSpeedFeature


class RerankerFeature(MindSpeedFeature):
    """Args for the generative reranker posttrain stage (`--stage reranker`)."""

    def __init__(self):
        super(RerankerFeature, self).__init__(feature_name="reranker", optimization_level=0)

    def validate_args(self, args):
        if args.stage != 'reranker':
            return
        if args.reranker_max_negatives < 1:
            raise ValueError('--reranker-max-negatives must be >= 1')
        if args.reranker_temperature <= 0:
            raise ValueError('--reranker-temperature must be positive')
        if args.reranker_positive_token == args.reranker_negative_token:
            raise ValueError('--reranker-positive-token and --reranker-negative-token '
                             'must differ')
        if args.reranker_margin < 0:
            raise ValueError('--reranker-margin must be >= 0')
        if args.reranker_pointwise_weight < 0 or args.reranker_rank_weight < 0:
            raise ValueError('--reranker-pointwise-weight / --reranker-rank-weight must be >= 0')
        if args.reranker_loss_type in ('pointwise_batchhard', 'pointwise_softplus') and (
                args.reranker_pointwise_weight + args.reranker_rank_weight <= 0):
            raise ValueError('--reranker-pointwise-weight + --reranker-rank-weight must be > 0')
        if (args.reranker_loss_type == 'pointwise' and args.reranker_pointwise_weight <= 0
                and args.reranker_teacher_weight <= 0):
            raise ValueError('--reranker-loss-type pointwise needs --reranker-pointwise-weight > 0 '
                             '(or a teacher term), otherwise the loss is identically 0')
        if args.reranker_teacher_weight < 0:
            raise ValueError('--reranker-teacher-weight must be >= 0')
        if args.reranker_teacher_margin_cap <= 0 or args.reranker_teacher_eps < 0:
            raise ValueError('--reranker-teacher-margin-cap must be > 0 and '
                             '--reranker-teacher-eps must be >= 0')
        if args.reranker_pointwise_form == 'full_vocab' and args.reranker_loss_type == 'listwise':
            raise ValueError('--reranker-pointwise-form full_vocab needs a pointwise loss type '
                             '(pointwise / pointwise_batchhard / pointwise_softplus); the listwise '
                             'loss has no per-sequence term')
        if args.reranker_listwise_form == 'multi_positive' and args.reranker_loss_type != 'listwise':
            raise ValueError('--reranker-listwise-form multi_positive needs --reranker-loss-type '
                             'listwise')

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--reranker-max-negatives', type=int, default=5,
                           help='Max negative docs per query group (actual group size is '
                                'variable: 1 pos + 1~N neg). Must match preprocess_data_'
                                'reranker.py --max-negatives.')
        group.add_argument('--reranker-loss-type', type=str, default='listwise',
                           choices=['listwise', 'pointwise', 'pointwise_batchhard',
                                    'pointwise_softplus'],
                           help='listwise: in-group softmax CE on the positive position '
                                '(= swift listwise_reranker); pointwise: per-sequence BCE '
                                'on the yes-no score (= swift pointwise_reranker, the '
                                'Qwen3-Reranker official SFT objective; the strict baseline '
                                'for the metric-loss runs); pointwise_batchhard: pointwise '
                                'BCE + batch-hard hinge [m + max_neg - min_pos]_+ on each '
                                'mixed group; pointwise_softplus: pointwise BCE + softplus(m '
                                '- (s_pos - s_neg)) averaged over all pos/neg pairs of each '
                                'mixed group (soft batch-hard, comparison). Per-sequence '
                                'labels come from the labels stream (preprocess '
                                '--emit-labels); legacy 1-pos data is read as first row = '
                                'positive. Pure (all-pos / all-neg) groups contribute the '
                                'pointwise term only.')
        group.add_argument('--reranker-listwise-form', type=str, default='ms_swift',
                           choices=['ms_swift', 'multi_positive'],
                           help='Form of the listwise loss. ms_swift (default): exact port of '
                                'ms-swift ListwiseRerankerLoss - the group is split at every '
                                'positive, each subgroup [this positive, next positive) (the '
                                'last positive runs to the group end) gets one softmax '
                                'cross-entropy with target = that positive (subgroup row 0), '
                                'subgroups shorter than 2 rows are skipped (ms-swift '
                                'LISTWISE_RERANKER_MIN_GROUP_SIZE = 2), averaged within the '
                                'group. With positives placed first only the last positive '
                                'carries the negatives. multi_positive: -log(sum of the softmax '
                                'probabilities of the positive positions), identical to ms_swift '
                                'on single-positive groups - the form the already-run listwise '
                                'jobs (commit b5250a28) used; select it explicitly to reproduce '
                                'them. Listwise loss type only.')
        group.add_argument('--reranker-pointwise-form', type=str, default='yes_no',
                           choices=['yes_no', 'full_vocab'],
                           help='Form of the per-sequence term of the pointwise loss types. '
                                'yes_no (default): BCE on the raw score logit(yes) - logit(no) '
                                '= two-way softmax over {yes, no} only (= ms-swift '
                                'pointwise_reranker). full_vocab: full-vocabulary token '
                                'cross-entropy at the last valid position with target token '
                                'yes / no, i.e. the ordinary SFT loss on the answer token (the '
                                'form stated in the Qwen3-Embedding and Yuanbao-Reranker '
                                'reports). Row-wise L_full = L_yes_no - log c with '
                                'c = p(yes) + p(no) <= 1 under the full softmax; on the '
                                '(z_yes, z_no) coordinates grad_full = c * grad_yes_no + '
                                '(c - 1) on the target coordinate, plus p_j pushing every '
                                'other token down (identical losses when c = 1). Scores, the '
                                'metric term, the teacher term and the reported metrics are '
                                'unchanged; adds the monitoring metrics reranker two way loss '
                                'and reranker yesno mass. Pointwise loss types only.')
        group.add_argument('--reranker-pointwise-weight', type=float, default=1.0,
                           help='lambda_pw: weight of the per-sequence BCE term in '
                                'pointwise_batchhard / pointwise_softplus.')
        group.add_argument('--reranker-rank-weight', type=float, default=0.1,
                           help='lambda_rank: weight of the metric (batch-hard / softplus) '
                                'term, averaged over the mixed groups of the micro-batch '
                                '(pure groups contribute no metric term). Default 0.1 = '
                                'pointwise : ranking term 10 : 1, the same weighting as '
                                'Yuanbao-Reranker L_SFT + 0.1 x L_rank (its ranking term is '
                                'the teacher hinge); ablate 0.1 / 0.3 / 1 with lambda_pw fixed.')
        group.add_argument('--reranker-margin', type=float, default=2.0,
                           help='margin m of the batch-hard hinge / softplus metric term, '
                                'in raw yes-no logit-difference units (batch-hard / softplus '
                                'losses only). Default 2.0 from the margin measurement in '
                                'analysis/17_metric_loss/MARGIN_EXPERIMENT.md.')
        group.add_argument('--reranker-teacher-weight', type=float, default=0.0,
                           help='lambda_teacher: weight of the teacher relative-supervision '
                                'term (Yuanbao-Reranker style one-sided hinge on teacher '
                                'score differences, see gen_reranker_trainer.loss_func). '
                                'Every train stream needs the teacher_scores stream (preprocess '
                                '--emit-labels with positive_scores / negative_scores in '
                                'the records or --teacher-scores-file); valid / test streams '
                                'may lack it (teacher term = 0 there). 0 = off (default, '
                                'works with any labels-stream data). Available for every loss '
                                'type; with listwise the pure (all-pos / all-neg) groups get '
                                'no in-group softmax objective and the teacher term '
                                '(pure_groups scope) is their only gradient source.')
        group.add_argument('--reranker-teacher-pairs', type=str, default='pure_groups',
                           choices=['pure_groups', 'all_groups', 'all_groups_plus_pos_neg',
                                    'pure', 'all'],
                           help='which pairs get the teacher term: pure_groups (default) '
                                '= same-label pairs (pos-pos / neg-neg) inside pure '
                                '(all-pos / all-neg) groups only, where the yes/no labels '
                                'carry no in-group order; all_groups = same-label pairs in '
                                'every group incl. mixed ones; all_groups_plus_pos_neg = '
                                'all_groups plus the pos-neg pairs whose teacher order '
                                'agrees with the label (t_pos - t_neg > eps; Yuanbao-'
                                'Reranker uses all pairs of its 1-pos groups). Legacy '
                                'aliases: pure = pure_groups, all = all_groups.')
        group.add_argument('--reranker-teacher-margin-cap', type=float, default=4.0,
                           help='cap of the per-pair teacher margin min(|t_i - t_j|, cap) '
                                'in raw teacher yes-no logit-difference units '
                                '(Yuanbao-Reranker uses 4).')
        group.add_argument('--reranker-teacher-eps', type=float, default=0.2,
                           help='pairs with |t_i - t_j| <= eps are skipped (no teacher '
                                'order; Yuanbao-Reranker uses 0.2).')
        group.add_argument('--reranker-teacher-group-gate', type=float, default=0.0,
                           help='E_g group gate threshold (Yuanbao-Reranker Eq. 11), in '
                                'teacher-score units like cap/eps. 0 = off: the whole gate '
                                'computation is skipped. When > 0, a mixed group whose best '
                                'negative beats its best positive by at least this margin '
                                '(max t_neg >= max t_pos + gate over non-missing scores) '
                                'exits distillation entirely - its same-label pairs are '
                                'skipped too and only the pointwise term keeps training it. '
                                '0.001 (one quantization step) reproduces the paper strict '
                                'form (ties pass). Pure groups are never gated (no pos-neg '
                                'order defined); a group with one side all-missing cannot '
                                'be judged and '
                                'stays. Off by default: the paper also applies the '
                                'data-side tau_neg screen (Eq. 7) which keeps every '
                                'trained negative a full 1.0 below the positive, so the '
                                'gate never fires there - this switch is the code-side '
                                'control. Adds the reranker teacher gated metric '
                                '(gated mixed groups / mixed groups).')
        group.add_argument('--reranker-temperature', type=float, default=1.0,
                           help='Softmax temperature of the listwise reranker loss '
                                '(listwise only).')
        group.add_argument('--reranker-positive-token', type=str, default='yes',
                           help='Score token treated as the positive label. Must match '
                                'preprocess_data_reranker.py --positive-token. Env '
                                'GENERATIVE_RERANKER_POSITIVE_TOKEN overrides (ms-swift compat).')
        group.add_argument('--reranker-negative-token', type=str, default='no',
                           help='Score token treated as the negative label. Must match '
                                'preprocess_data_reranker.py --negative-token. Env '
                                'GENERATIVE_RERANKER_NEGATIVE_TOKEN overrides (ms-swift compat).')
        group.add_argument('--reranker-drop-groups', type=str, default='none',
                           choices=['none', 'all_negative', 'all_pure'],
                           help='Train-time group filter. none (default): every group of '
                                'the train streams is sampled. all_negative: groups whose '
                                'labels are all 0 stay out of the training pool (under a '
                                'pointwise loss they only push every score down; under '
                                'listwise they contribute no loss). all_pure: all-negative '
                                'and all-positive groups stay out (only mixed groups are '
                                'trained on). Train streams only - valid / test are unchanged '
                                '- and the multi-stream proportions follow the kept group '
                                'counts, so fewer optimizer steps per epoch. Streams without '
                                'a labels stream are never filtered (legacy first-row-'
                                'positive data has no all-negative groups).')
        group.add_argument('--eval-on-start', action='store_true', default=False,
                           help='Evaluate on the validation set once before training '
                                'starts (= ms-swift --eval_on_start true); useful as the '
                                'baseline of a finetuned starting checkpoint.')
