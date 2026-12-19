"""Bounded training-only turn search for Watcher. Never run on evaluation seeds."""
import numpy as np


class TurnTeacher:
    def __init__(self, native, depth=5, width=5):
        if depth < 1 or width < 1:
            raise ValueError('Turn search needs a positive depth and width')
        self.depth = depth
        self.width = width
        self.hand = native.OBS_LAYOUT['hand'][0]
        self.player = native.OBS_LAYOUT['player'][0]
        self.foe = native.OBS_LAYOUT['monsters'][0]
        self.stance = native.OBS_LAYOUT['class'][0] + 1
        self.boss = native.ROOM_NAMES.index('BOSS') + 1
        self.miracle = native.CARD_IDS.index('Miracle') + 1
        self.power = set(np.flatnonzero(native.CARD_FACTS[0, :, native.CARD_FACT_NAMES.index('power')]) + 1)
        self.weak, self.vuln = [native.MONSTER_BASE + native.MONSTER_STATUS_NAMES.index(k)
                                for k in ('WEAK', 'VULNERABLE')]

    def groups(self, obs, mask):
        # Permuting identical copies must not turn an equivalent action into a negative.
        result = {}
        for act in np.flatnonzero(mask[:50]):
            pos = self.hand + 6 * (int(act) // 5)
            key = (int(obs[pos]), obs[pos+1], obs[pos+2], int(act) % 5)
            result.setdefault(key, []).append(int(act))
        return result

    def score(self, x, initial, bonus, finished):
        if not x[7] or x[3] != initial[3]:
            return 1000. + min(0., float(x[0] - initial[0])) * 3.
        total = incoming = 0.
        for i in range(self.foe, self.foe+260, 52):
            if x[i] and not x[i+4] and not x[i+5]:
                total += max(0., float(x[i+1])) + .55 * float(x[i+3]) + 7.
                incoming += float(x[i+8] * x[i+9])
                bonus += 3. * min(2., float(x[i+self.vuln])) + 2. * min(2., float(x[i+self.weak]))
        p = self.player
        lost = float(initial[0] - x[0])
        if not finished:
            lost += max(0., incoming - float(x[p+2]))
        if lost >= initial[0]:
            return -10000. - lost
        # A point of damage is worth less than a point of health spent to deal it.
        weight = 2. if initial[8] == self.boss else 3.
        return bonus - total - weight * lost + (0., 5., .5, 6.)[int(x[self.stance])]

    def best(self, env, x, card, action):
        """Best leaf after this card. Stop on a new turn, selection prompt, or room exit."""
        frontier = [(env, action, card, 0.)]
        best = -np.inf
        for level in range(self.depth):
            candidates = {}
            for state, move, identity, bonus in frontier:
                after = state.clone()
                after.record = False
                if not after.step(move):
                    raise RuntimeError('Invalid simulated card')
                if after.lost:
                    best = max(best, -20000.)
                    continue
                y = after.observe()
                bonus += 9. * (identity in self.power) - 3. * (identity == self.miracle)
                ended = y[self.player+4] != x[self.player+4]
                score = self.score(y, x, bonus, ended)
                if after.won or not y[7] or y[3] != x[3]:
                    return score
                best = max(best, score)
                if ended or y[self.player+7] != 1 or level + 1 == self.depth:
                    continue
                key = y.tobytes()
                if key not in candidates or candidates[key][0] < score:
                    candidates[key] = (score, after, y, bonus)
            frontier = []
            for _, state, y, bonus in sorted(candidates.values(), key=lambda z: -z[0])[:self.width]:
                for key, actions in self.groups(y, state.mask()).items():
                    frontier.append((state, actions[0], key[0], bonus))
            if not frontier:
                break
        return best

    def label(self, env, x, mask):
        if not x[7] or x[self.player+7] != 1:
            return None
        groups = self.groups(x, mask)
        if len(groups) < 2:
            return None
        scores = np.full(50, -np.inf, dtype=np.float32)
        for key, actions in groups.items():
            scores[actions] = self.best(env, x, key[0], actions[0])
        return scores


def replay_training_games(games):
    """Each worker reconstructs its own native states from logged training actions."""
    from headless import simulator

    native = simulator()
    teacher = TurnTeacher(native)
    samples = []
    for game in games:
        if game['character'] != 'WATCHER' or game['ascension'] or game['final_act']:
            raise ValueError('Expected Watcher A0 training game')
        env = native.Env()
        env.reset(game['seed'], 0, False, 'WATCHER')
        env.record = False
        for action in game['actions']:
            if action < native.ACT_POTION:
                x = env.observe()
                scores = teacher.label(env, x, env.mask())
                if scores is not None:
                    samples.append((x, scores, action, game['seed']))
            if not env.step(action):
                raise RuntimeError('Training replay rejected an action')
        if (bool(env.done) == bool(game['truncated']) or env.won != game['won']
                or env.floor != game['floor'] or len(game['actions']) != game['steps']):
            raise RuntimeError('Training replay did not recover the recorded outcome')
    return tuple(np.array(col) for col in zip(*samples))
