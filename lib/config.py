from argparse import ArgumentParser

BATCHNORM_MOMENTUM = 0.01


class Config(object):
    """Wrapper class for model hyperparameters."""

    def __init__(self):
        # ------------------------------
        # SAFE DEFAULTS
        # ------------------------------
        self.mode = 'predcls'
        self.save_path = 'data/'
        self.model_path = None
        self.data_path = '/Users/nishanthn/Desktop/Btechproject 2/'
        self.datasize = 'large'
        self.ckpt = None
        self.optimizer = 'adamw'
        self.bce_loss = False
        self.lr = 1e-5
        self.enc_layer = 1
        self.dec_layer = 3
        self.nepoch = 10

        # argparse
        self.parser = self.setup_parser()
        self.args = vars(self.parser.parse_args())

        # overwrite defaults with parsed args
        self.__dict__.update(self.args)

    def setup_parser(self):
        parser = ArgumentParser(description='STTran Training/Testing Config')

        # Mode
        parser.add_argument(
            '-mode',
            default='predcls',
            type=str,
            help='predcls / sgcls / sgdet'
        )

        # Save path
        parser.add_argument(
            '-save_path',
            default='data/',
            type=str
        )

        # Model checkpoint
        parser.add_argument(
            '-model_path',
            default=None,
            type=str
        )

        # Dataset path
        parser.add_argument(
            '-data_path',
            default='/Users/nishanthn/Desktop/Btechproject 2/',
            type=str
        )

        # Dataset size
        parser.add_argument(
            '-datasize',
            default='large',
            type=str,
            help='mini / large'
        )

        parser.add_argument(
            '-ckpt',
            default=None,
            type=str
        )

        parser.add_argument(
            '-optimizer',
            default='adamw',
            type=str
        )

        parser.add_argument(
            '-lr',
            default=1e-5,
            type=float
        )

        parser.add_argument(
            '-nepoch',
            default=10,
            type=int
        )

        parser.add_argument(
            '-enc_layer',
            default=1,
            type=int
        )

        parser.add_argument(
            '-dec_layer',
            default=3,
            type=int
        )

        parser.add_argument(
            '-bce_loss',
            action='store_true'
        )

        return parser