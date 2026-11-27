from mindspeed.features_manager.feature import MindSpeedFeature


class InklingSConvFeature(MindSpeedFeature):

    def __init__(self):
        super().__init__('inkling-sconv', optimization_level=0)

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--sconv-mode', type=str, default='none',
                           help='Inkling-style short convs inside attention on the a0 skeleton '
                                '(spec: inkling_sconv_spec). full = 4 convs/layer (k/v after the '
                                'K/V projections pre-RoPE + attn/mlp residual-branch outputs; arm '
                                'e1); kv = K/V convs only (arm e1kv); none = off. Identity init '
                                '(y=conv(x)+x==x at iter 1), iso-param within the a0 ±1% band.')
        group.add_argument('--sconv-kernel-size', type=int, default=4,
                           help='Kernel size of the inkling sconv arms (Inkling and Kimi Linear '
                                'both use 4).')

    def validate_args(self, args):
        if getattr(args, 'sconv_mode', 'none') == 'none':
            return
        if args.sconv_mode not in ('full', 'kv'):
            raise AssertionError(
                "--sconv-mode supports full/kv/none (got '{}').".format(args.sconv_mode))
        if args.sconv_kernel_size < 2:
            raise AssertionError('--sconv-kernel-size must be >= 2.')
        if getattr(args, 'tensor_model_parallel_size', 1) > 1:
            raise AssertionError(
                '--sconv-mode != none needs tensor-model-parallel-size 1 '
                '(conv weights are not TP-replicated in this arm family).')
        if getattr(args, 'context_parallel_size', 1) > 1:
            # K/V convs run on the CP-local shard pre-all2all; the left
            # boundary of each shard misses its k-1 halo tokens. Halo wiring
            # exists only for the d-group mixer; until ported, refuse CP.
            raise AssertionError(
                '--sconv-mode != none needs context-parallel-size 1 '
                '(K/V sconv halo under CP is not wired in this arm family).')

    def register_patches(self, patch_manager, args):
        # Module selection happens via --spec inkling_sconv_spec; no patch.
        return
