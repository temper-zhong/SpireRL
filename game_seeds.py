"""Use the same numeric evaluation panel in the simulator and CommunicationMod."""

from supervisor import atomic_json


SEED_ALPHABET = '0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ'


def game_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Expected a nonnegative signed 64-bit game seed')
    digits = ''
    while seed:
        seed, digit = divmod(seed, len(SEED_ALPHABET))
        digits = SEED_ALPHABET[digit] + digits
    return digits or '0'


def check_game_seed(expected, received):
    if received not in (expected, str(expected), game_seed(expected)):
        raise RuntimeError(f'Unexpected active game seed {received!r}, expected {expected}')


def configure_evaluation(actions, game_class, report):
    """Keep the numeric seed in upstream metrics, converting only the START command."""
    original_parse = game_class.from_json.__func__
    expected = None
    verified = []

    class EvaluationStart(actions.StartGameAction):
        def execute(self, coordinator):
            nonlocal expected
            if self.seed is None:
                raise ValueError('A fixed evaluation seed is required for every game')
            expected = int(self.seed)
            original = self.seed
            self.seed = game_seed(expected)
            try:
                super().execute(coordinator)
            finally:
                self.seed = original

    def parse(cls, raw, commands):
        if expected is not None:
            received = raw.get('seed')
            check_game_seed(expected, received)
            if not verified or verified[-1]['seed'] != expected:
                verified.append({'seed': expected, 'game_seed': game_seed(expected), 'received': received})
                atomic_json(report, verified)
        return original_parse(cls, raw, commands)

    actions.StartGameAction = EvaluationStart
    game_class.from_json = classmethod(parse)
