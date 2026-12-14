"""Project CommunicationMod's visible state and commands onto native schema v3."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import re

import numpy as np


ROOMS = {
    'M': 'MONSTER', 'E': 'ELITE', '?': 'EVENT', 'T': 'TREASURE', '$': 'SHOP', 'R': 'REST', 'B': 'BOSS',
    'MonsterRoom': 'MONSTER', 'MonsterRoomElite': 'ELITE', 'MonsterRoomBoss': 'BOSS',
    'EventRoom': 'EVENT', 'NeowRoom': 'EVENT', 'TreasureRoom': 'TREASURE', 'TreasureRoomBoss': 'BOSS_TREASURE',
    'RestRoom': 'REST', 'ShopRoom': 'SHOP',
}
SCREENS = {
    'EVENT': 'EVENT', 'COMBAT_REWARD': 'REWARDS', 'CARD_REWARD': 'REWARDS', 'BOSS_REWARD': 'BOSS_RELIC',
    'GRID': 'CARD_SELECT', 'HAND_SELECT': 'CARD_SELECT', 'MAP': 'MAP', 'CHEST': 'TREASURE', 'REST': 'REST',
    'SHOP_ROOM': 'SHOP', 'SHOP_SCREEN': 'SHOP',
}
MONSTER_ALIASES = {
    'FuzzyLouseNormal': 'RED_LOUSE', 'FuzzyLouseDefensive': 'GREEN_LOUSE',
    'SlaverBlue': 'BLUE_SLAVER', 'SlaverRed': 'RED_SLAVER',
    'GremlinFat': 'FAT_GREMLIN', 'GremlinThief': 'SNEAKY_GREMLIN', 'GremlinWarrior': 'MAD_GREMLIN',
    'GremlinWizard': 'GREMLIN_WIZARD', 'GremlinTsundere': 'SHIELD_GREMLIN',
    'Transient': 'TRANSIENT', 'Maw': 'THE_MAW', 'Champ': 'THE_CHAMP', 'Collector': 'THE_COLLECTOR',
    'Darkling': 'DARKLING', 'Shield': 'SPIRE_SHIELD', 'Spear': 'SPIRE_SPEAR', 'CorruptHeart': 'CORRUPT_HEART',
    'Donu': 'DONU', 'Deca': 'DECA', 'Spiker': 'SPIKER', 'Repulsor': 'REPULSOR', 'Exploder': 'EXPLODER',
}
POWER_ALIASES = {
    'Weakened': 'WEAK', 'Weak': 'WEAK', 'Regenerate': 'REGEN', 'Dexterity': 'DEXTERITY',
    'Draw Reduction': 'DRAW_REDUCTION', 'No Draw': 'NO_DRAW', 'NoBlockPower': 'NO_BLOCK',
    'Anger': 'ANGRY', 'Focus': 'FOCUS', 'Lockon': 'LOCK_ON', 'Temporary Strength': 'LOSE_STRENGTH',
    'Temporary Dexterity': 'LOSE_DEXTERITY', 'Electrodynamics': 'ELECTRO',
    'Next Turn Block': 'NEXT_TURN_BLOCK', 'Retain Hand': 'EQUILIBRIUM', 'Draw Card': 'DRAW_CARD_NEXT_TURN',
}
SELECT_TASKS = {
    'armaments': 1, 'nilryscodex': 2, 'discovery': 3, 'dualwield': 4, 'truegrit': 5,
    'burningpact': 5, 'fiendfire': 6, 'secondwind': 6, 'severysoul': 6, 'elixir': 6,
    'exhume': 7, 'forethought': 8, 'calculatedgamble': 9, 'gamblersbrew': 9, 'gamblingchip': 9,
    'headbutt': 10, 'hologram': 11, 'liquidmemories': 12, 'meditate': 13,
    'nightmare': 14, 'recycle': 15, 'secrettechnique': 16, 'secretweapon': 17, 'seek': 18,
    'setup': 19, 'warcry': 20, 'survivor': 21, 'acrobatics': 21, 'prepared': 21,
    'welllaidplans': 22, 'omniscience': 24, 'wish': 25, 'stancepotion': 26, 'foreigninfluence': 27,
}
NEOW_REWARDS = (
    ('choose a card to obtain', 1), ('obtain a random rare card', 2), ('remove a card', 3),
    ('upgrade a card', 4), ('transform a card', 5), ('choose a colorless card', 6),
    ('3 random potions', 7), ('random common relic', 8), ('enemies in your next three combats', 10),
    ('100 gold', 11), ('choose a rare colorless card', 12), ('remove 2 cards', 13),
    ('random rare relic', 14), ('choose a rare card', 15), ('250 gold', 16),
    ('transform 2 cards', 17), ('random boss relic', 19),
)
NEOW_COSTS = (('lose all gold', 4), ('obtain a curse', 5),
              ('take ', 6), ('lose your starter', 7), ('lose your starting', 7))
REST_ACTIONS = {'rest': 0, 'smith': 1, 'recall': 2, 'lift': 3, 'toke': 4, 'dig': 5}


def key(value):
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def vocabulary(values, offset=1):
    return {key(value): i for i, value in enumerate(values, offset)}


@dataclass
class LiveFrame:
    observation: np.ndarray
    commands: dict
    forced: str | None = None

    @property
    def mask(self):
        mask = np.zeros(146, dtype=bool)
        mask[list(self.commands)] = True
        return mask


class LiveBridge:
    def __init__(self, native, *, final_act=False):
        self.native = native
        self.final_act = final_act
        self.cards = vocabulary(native.CARD_IDS)
        self.relics = vocabulary(native.RELIC_NAMES) | {'circlet': native.RELIC_NAMES.index('Circlet') + 1}
        self.potions = vocabulary(native.POTION_NAMES)
        self.monsters = vocabulary(native.MONSTER_NAMES)
        self.player_status = vocabulary(native.PLAYER_STATUS_NAMES, 0)
        self.monster_status = vocabulary(native.MONSTER_STATUS_NAMES, 0)
        self.intents = vocabulary(native.INTENT_NAMES)
        self.stances = vocabulary(native.STANCE_NAMES, 0)
        self.orbs = vocabulary(native.ORB_NAMES)
        self.events = vocabulary(native.EVENT_NAMES)
        self.bosses = vocabulary(native.ENCOUNTER_NAMES)
        self.rooms = vocabulary(native.ROOM_NAMES)
        self.screens = vocabulary(native.SCREEN_NAMES, 0)
        self.choice_kinds = vocabulary(native.CHOICE_KINDS, 0)
        self.missing = Counter()
        self.reset()

    def reset(self):
        self.location = (-1, -1)
        self.next_location = {}
        self.pending_item = ''
        self.pending_items = {}
        self.neow_max_hp = None
        self.nightmares = []
        self.nightmare_options = {}
        self.turn = None
        self.left_shop = False

    def sent(self, command):
        if getattr(self, 'screen_name', None) == 'SHOP_SCREEN' and command == 'leave':
            self.left_shop = True
        if command in self.next_location:
            self.location = self.next_location[command]
        if command in self.pending_items:
            self.pending_item = self.pending_items[command]
        if self.pending_item == 'nightmare' and command.startswith('choose '):
            item = self.nightmare_options.get(command)
            if item is not None:
                self.nightmares.append(item)

    def block(self, observation, name):
        offset, count, width = self.native.OBS_LAYOUT[name]
        return observation[offset:offset + count * width].reshape(count, width)

    def entity(self, item, table, kind, default=0):
        for name in (item.get('id'), item.get('name')):
            if key(name) in table:
                return table[key(name)]
        self.missing[(kind, item.get('id') or item.get('name') or 'unreported')] += 1
        return default

    def card(self, item):
        return self.entity(item, self.cards, 'card', 1), int(item.get('upgrades', 0) > 0)

    def potion(self, item):
        if key(item.get('id')) in ('potionslot', 'emptypotionslot', ''):
            return 0
        return self.entity(item, self.potions, 'potion')

    def powers(self, items, table, target):
        for item in items:
            name = item.get('id', '')
            index = table.get(key(POWER_ALIASES.get(name, name)))
            if index is not None:
                target[index] = item.get('amount', 1)

    def projection(self, message):
        game = message['game_state']
        screen_type = game.get('screen_type', 'NONE')
        self.screen_name = screen_type
        if screen_type not in ('SHOP_ROOM', 'SHOP_SCREEN'):
            self.left_shop = False
        screen = game.get('screen_state') or {}
        mode = set(message.get('available_commands') or ())
        listed = game.get('choice_list') or []
        combat = game.get('combat_state') or {}
        battle = bool(combat) and game.get('room_phase') == 'COMBAT'
        selecting = battle and screen_type in ('HAND_SELECT', 'GRID', 'CARD_REWARD')
        self.next_location, self.pending_items, self.nightmare_options = {}, {}, {}
        observation = np.zeros(self.native.OBS_SIZE, dtype=np.float32)
        blocks = {name: self.block(observation, name) for name in self.native.OBS_LAYOUT}
        global_state, player, character = blocks['global'][0], blocks['player'][0], blocks['class'][0]
        frame = LiveFrame(observation, {})
        deck = game.get('deck') or []
        relics = game.get('relics') or []
        potions = game.get('potions') or []
        hp, max_hp = game['current_hp'], game['max_hp']
        if game['floor'] == 0 and self.neow_max_hp is None:
            self.neow_max_hp = max_hp
        screen_name = 'BATTLE' if battle else SCREENS.get(screen_type, 'INVALID')
        global_state[:10] = (
            hp, max_hp, game.get('gold', 0), game['floor'], game['act'], game.get('ascension_level', 0),
            self.screens[key(screen_name)], int(battle),
            self.rooms[key(ROOMS.get(game.get('room_type'), 'NONE'))],
            self.events.get(key(screen.get('event_name')), 0) if screen_type == 'EVENT' else 0,
        )
        if screen_type == 'MAP' and screen.get('current_node'):
            node = screen['current_node']
            self.location = (node['x'], node['y'])
        global_state[10:12] = self.location
        global_state[15:17] = self.bosses.get(key(game.get('act_boss')), 1), len(potions)
        global_state[22:26] = len(deck), len(relics), -1, -1
        global_state[29] = -1
        global_state[31] = (2 if screen.get('victory') else 0) if screen_type == 'GAME_OVER' else 1
        character[0] = {'IRONCLAD': 1, 'THE_SILENT': 2, 'SILENT': 2, 'DEFECT': 3, 'WATCHER': 4}[game['class']]
        for row, card in zip(blocks['deck'], deck):
            row[:] = self.card(card)
        for row, relic in zip(blocks['relics'], relics):
            row[:] = self.entity(relic, self.relics, 'relic', 181), max(0, relic.get('counter', -1) + 1)
        width = blocks['monsters'].shape[0]
        monsters = combat.get('monsters') or []
        targets = [i for i, monster in enumerate(monsters[:width]) if not monster.get('is_gone')
                   and not monster.get('half_dead') and monster['current_hp'] > 0]
        for i, potion in enumerate(potions[:5]):
            global_state[17 + i] = self.potion(potion)
            if 'potion' not in mode or selecting:
                continue
            if potion.get('can_discard'):
                frame.commands[self.native.ACT_DISCARD + i] = f'potion discard {i}'
            if potion.get('can_use'):
                targeted = potion.get('requires_target')
                for target in (targets if targeted else [0]):
                    frame.commands[self.native.ACT_POTION + width * i + target] = (
                        f'potion use {i} {target}' if targeted else f'potion use {i}'
                    )
                    self.pending_items[frame.commands[self.native.ACT_POTION + width * i + target]] = key(potion.get('name'))
        for node in game.get('map') or []:
            x, y = node['x'], node['y']
            if 0 <= x < 7 and 0 <= y < 15:
                edges = sum(1 << (child['x'] - x + 1) for child in node.get('children', ())
                            if abs(child['x'] - x) <= 1)
                blocks['map'][7 * y + x] = self.rooms[key(ROOMS.get(node['symbol'], 'NONE'))], edges
        if battle:
            self.combat(frame, blocks, game, combat, targets, selecting, mode, listed, screen)
        if not battle or (battle and screen_type == 'GRID' and not frame.commands):
            self.screen(frame, blocks, screen_type, screen, mode, listed, game)
        if screen_type != 'GAME_OVER' and frame.forced is None and not frame.commands:
            frame.forced = next((word for word in ('confirm', 'proceed', 'skip', 'leave', 'cancel', 'return')
                                 if word in mode), None)
            if frame.forced is None and 'choose' in mode and listed:
                frame.forced = 'choose 0'
        return frame

    def choice(self, frame, blocks, slot, command, kind, *values):
        if not 0 <= slot < self.native.N_CHOICES:
            return
        row = blocks['choices'][slot]
        row[0] = self.choice_kinds[key(kind)]
        row[1:1 + len(values)] = values
        if command is not None:
            row[5] = 1
            frame.commands[self.native.ACT_CHOOSE + slot] = command

    def combat(self, frame, blocks, game, combat, targets, selecting, mode, listed, screen):
        global_state, player, character = blocks['global'][0], blocks['player'][0], blocks['class'][0]
        info = combat.get('player') or {}
        hand, draw = combat.get('hand') or [], combat.get('draw_pile') or []
        turn = combat.get('turn', 0)
        if getattr(self, 'turn', None) != turn:
            self.nightmares.clear()
        self.turn = turn
        player[:8] = (game['current_hp'], game['max_hp'], info.get('block', 0), info.get('energy', 0),
                      turn, len(hand), len(draw), 2 if selecting else 1)
        player_powers = info.get('powers') or []
        self.powers(player_powers, self.player_status, player[self.native.N_PLAYER_BASE:])
        amounts = {key(p.get('id')): p.get('amount', 0) for p in player_powers}
        character[1] = self.stances.get(key(game.get('stance')), 0)
        orbs = info.get('orbs') or []
        character[2] = min(game.get('max_orbs', len(orbs)), self.native.MAX_ORBS)
        for i, orb in enumerate(orbs[:self.native.MAX_ORBS]):
            start = self.native.CLASS_ORBS + i * self.native.ORB_W
            character[start:start + 3] = (self.orbs.get(key(orb.get('id')), 1),
                                          orb.get('passive_amount', 0), orb.get('evoke_amount', 0))
        retain = self.native.CLASS_RETAIN
        character[retain + 10] = amounts.get('welllaidplans', 0)
        for i, (card_id, upgraded, count) in enumerate(self.nightmares[:4]):
            character[retain + 11 + 3 * i:retain + 14 + 3 * i] = card_id, upgraded, count
        character[self.native.CLASS_DEFECT:self.native.CLASS_DEFECT + 6] = [
            amounts.get(power, 0) for power in ('storm', 'heatsink', 'machinelearning', 'selfrepair')
        ] + [combat.get('lightning_channeled', 0), combat.get('frost_channeled', 0)]
        character[-2:] = [amounts.get(power, 0) for power in ('mentalfortress', 'rushdown')]
        selected = {item.get('uuid') for item in (screen.get('selected') or screen.get('selected_cards') or [])
                    if item.get('uuid')}
        width = len(blocks['monsters'])
        hide_intent = any(key(relic.get('id')) == 'runicdome' for relic in game.get('relics', []))
        for i, (row, monster) in enumerate(zip(blocks['monsters'], combat.get('monsters') or [])):
            raw = monster.get('id')
            alias = MONSTER_ALIASES.get(raw)
            monster_id = self.monsters[key(alias)] if alias else self.entity(monster, self.monsters, 'monster', 1)
            alive = i in targets
            intent = key(monster.get('intent')) if not hide_intent else 'none'
            attack = alive and intent.startswith('attack')
            row[:10] = (monster_id, monster['current_hp'], monster['max_hp'], monster.get('block', 0),
                        int(monster.get('is_gone', False) or (monster['current_hp'] <= 0 and not monster.get('half_dead'))),
                        int(monster.get('half_dead', False)), int(alive),
                        self.intents.get(intent, self.intents['unknown']) if alive else 0,
                        max(0, monster.get('move_adjusted_damage', 0)) if attack else 0,
                        max(0, monster.get('move_hits', 0)) if attack else 0)
            self.powers(monster.get('powers') or [], self.monster_status, row[self.native.MONSTER_BASE:])
        for i, (row, card) in enumerate(zip(blocks['hand'], hand)):
            card_id, upgraded = self.card(card)
            playable = not selecting and card.get('is_playable', False)
            targeted = card.get('has_target', False)
            row[:] = card_id, upgraded, card.get('cost_for_turn', card.get('cost', 0)), playable, targeted, (
                card.get('uuid') in selected
            )
            character[retain + i] = bool(card.get('retain') or card.get('self_retain'))
            if 'play' in mode and playable and not selecting:
                for target in (targets if targeted else [0]):
                    command = f'play {i + 1} {target}' if targeted else f'play {i + 1}'
                    frame.commands[self.native.ACT_PLAY + width * i + target] = command
                    self.pending_items[command] = key(card.get('id'))
        for name, cards in (('draw', draw), ('discard', combat.get('discard_pile') or []),
                            ('exhaust', combat.get('exhaust_pile') or [])):
            entries = [self.card(card) for card in cards]
            for row, card in zip(blocks[name], sorted(entries) if name == 'draw' else entries):
                row[:] = card
        if self.screen_name == 'CARD_REWARD':
            # Discovery and card-generating potions open a choice inside combat.
            # The simulator represents this as CARD_SELECT with the battle still active.
            task = SELECT_TASKS.get(self.pending_item)
            global_state[26:29] = task if task in (2, 3, 25, 26, 27) else 3, 1, 0
            self.screen(frame, blocks, self.screen_name, screen, mode, listed, game)
        elif selecting:
            cards = screen.get('hand') or screen.get('cards') or []
            task = SELECT_TASKS.get(self.pending_item, 0)
            if not task and screen.get('for_scry'):
                task = 23
            global_state[26:29] = task, screen.get('max_cards', screen.get('num_cards', 0)), len(selected)
            original = {card.get('uuid'): i for i, card in enumerate(hand) if card.get('uuid')}
            for command, index, card in self.card_choices(cards, listed, 'choose' in mode):
                slot = original.get(card.get('uuid'), index) if 'hand' in screen else index
                card_id, upgraded = self.card(card)
                self.choice(frame, blocks, slot, command, 'CARD', card_id, upgraded, int(card.get('uuid') in selected))
                if command:
                    self.nightmare_options[command] = (card_id, upgraded, 3)
            if 'confirm' in mode:
                frame.commands[self.native.ACT_CONFIRM] = 'confirm'
        elif 'end' in mode:
            frame.commands[self.native.ACT_END_TURN] = 'end'

    @staticmethod
    def card_choices(cards, listed, allowed):
        matching = defaultdict(deque)
        for i, name in enumerate(listed):
            matching[key(name)].append(i)
        for i, card in enumerate(cards):
            candidates = matching[key(card.get('name'))]
            command = f'choose {candidates.popleft()}' if allowed and candidates else None
            yield command, i, card

    def screen(self, frame, blocks, name, screen, mode, listed, game):
        choose = 'choose' in mode
        make = lambda i: f'choose {i}' if choose and i < len(listed) else None
        choice = lambda i, command, kind, *values: self.choice(frame, blocks, i, command, kind, *values)
        g = blocks['global'][0]
        if name == 'MAP':
            if screen.get('boss_available') and choose:
                choice(0, make(0), 'MAP_NODE', 0, self.rooms['boss'])
            for i, node in enumerate(screen.get('next_nodes') or []):
                x, y = node['x'], node['y']
                command = make(i)
                choice(x, command, 'MAP_NODE', x, self.rooms[key(ROOMS.get(node['symbol'], 'NONE'))])
                if command:
                    self.next_location[command] = x, y
        elif name in ('CARD_REWARD', 'GRID'):
            if name == 'GRID':
                g[26:29] = (next((index for flag, index in (('for_upgrade', 3), ('for_purge', 4),
                                                            ('for_transform', 1)) if screen.get(flag)), 0),
                            screen.get('num_cards', 0), len(screen.get('selected_cards') or []))
            cards = screen.get('cards') or []
            for command, index, card in self.card_choices(cards, listed, choose):
                choice(index, command, 'CARD', *self.card(card))
            if name == 'CARD_REWARD':
                if screen.get('bowl_available') and 'bowl' in mode:
                    choice(len(cards), 'bowl', 'SINGING_BOWL')
                if 'skip' in mode:
                    choice(len(cards) + int(bool(screen.get('bowl_available'))), 'skip', 'SKIP')
            elif 'confirm' in mode:
                frame.commands[self.native.ACT_CONFIRM] = 'confirm'
        elif name == 'COMBAT_REWARD':
            rewards = screen.get('rewards') or []
            for i, reward in enumerate(rewards):
                kind = reward.get('reward_type')
                if kind == 'CARD' and make(i):
                    frame.forced = make(i)
                    break
                if kind in ('GOLD', 'STOLEN_GOLD'):
                    choice(i, make(i), 'GOLD', reward.get('gold', 0))
                elif kind == 'RELIC':
                    choice(i, make(i), 'RELIC', self.entity(reward.get('relic') or {}, self.relics, 'relic', 181))
                elif kind == 'POTION' and any(g[17:17 + int(g[16])] == 0):
                    choice(i, make(i), 'POTION', self.potion(reward.get('potion') or {}))
                elif self.final_act and kind in ('EMERALD_KEY', 'SAPPHIRE_KEY'):
                    choice(i, make(i), 'KEY', 1 if kind == 'EMERALD_KEY' else 2)
            if 'proceed' in mode:
                choice(len(rewards), 'proceed', 'SKIP')
        elif name == 'BOSS_REWARD':
            for i, relic in enumerate(screen.get('relics') or []):
                choice(i, make(i), 'RELIC', self.entity(relic, self.relics, 'relic', 181))
            if 'skip' in mode or 'proceed' in mode:
                choice(3, 'skip' if 'skip' in mode else 'proceed', 'SKIP')
        elif name == 'SHOP_SCREEN':
            for command, i, card in self.card_choices(screen.get('cards') or [], listed, choose):
                if i < 7:
                    choice(i, command, 'CARD', *self.card(card), card.get('price', 0))
            for start, table, kind in ((7, self.relics, 'RELIC'), (10, self.potions, 'POTION')):
                for command, i, item in self.card_choices(screen.get(kind.lower() + 's') or [], listed, choose):
                    if i < 3 and (kind != 'POTION' or any(g[17:17 + int(g[16])] == 0)):
                        choice(start + i, command, kind, self.entity(item, table, kind.lower()), 0, item.get('price', 0))
            if 'purge' in listed:
                choice(13, make(listed.index('purge')), 'CARD_REMOVE', 0, 0, screen.get('purge_cost', 0))
            if 'leave' in mode:
                choice(14, 'leave', 'SKIP')
        elif name == 'SHOP_ROOM' and choose:
            frame.forced = 'proceed' if self.left_shop and 'proceed' in mode else 'choose 0'
        elif name == 'REST':
            for i, option in enumerate(listed):
                if option == 'recall' and not self.final_act:
                    continue
                slot = REST_ACTIONS.get(option, 6)
                choice(slot, make(i), 'REST_OPTION', slot)
        elif name == 'CHEST':
            g[30] = {'SmallChest': 1, 'MediumChest': 2, 'LargeChest': 3}.get(screen.get('chest_type'), 0)
            if 'open' in listed:
                choice(0, make(listed.index('open')), 'OPEN_CHEST')
            if 'proceed' in mode:
                choice(1, 'proceed', 'SKIP')
        elif name == 'EVENT':
            options = [option for option in screen.get('options') or [] if not option.get('disabled')]
            if not options:
                options = [{'label': label} for label in listed]
            for i, option in enumerate(options):
                slot = option.get('choice_index', i)
                label = str(option.get('label') or option.get('text') or '').lower()
                bonus = next((bonus for text, bonus in NEOW_REWARDS if text in label), 0)
                if bonus_hp := re.search(r'max hp \+(\d+)', label):
                    bonus = 18 if int(bonus_hp[1]) >= 0.15 * (self.neow_max_hp or game['max_hp']) else 9
                if game.get('room_type') == 'NeowRoom' and bonus:
                    cost = 3 if re.search(r'lose \d+ max hp', label) else next(
                        (cost for text, cost in NEOW_COSTS if text in label), 2
                    )
                    choice(slot, make(i), 'NEOW_OPTION', bonus, cost)
                else:
                    choice(slot, make(i), 'EVENT_OPTION', slot)
