"""Synthetic multi-turn recall conversations: state facts, chat, then ask about them.

The user states 1-3 facts (name, pet, colour, place, ...), some ordinary TinyChat
turns follow as distractors, then the user asks about one or two of the facts.
Answering correctly requires reading earlier turns; the answer cannot be
memorized because the values are random.

Names, places, foods and toys are split into disjoint train / probe pools, so the
probe set only contains values the model never saw during fine-tuning: a hit means
the value was copied from context. Colours and ages are small closed sets shared by
both pools; scores are reported per slot so this is visible.

    python -m src.data.recall --output-dir data/qa_recall --probe-out data/qa_recall/probes.jsonl
"""
import json
from pathlib import Path
import random

NAMES = """Sam Mia Leo Ava Max Zoe Ben Ivy Tom Amy Dan Eve Jack Rose Finn Lucy Noah Ella Owen Lily Liam Emma Ryan
Anna Kai Ruby Theo Nora Luke Grace Hugo Chloe Adam Sara Eli Maya Jake Iris Cole Hannah Seth Jade Paul Clara Omar
Lena Ravi Nina Ezra Tess Felix Alice Oscar Bella Henry Daisy Milo Hazel Arlo Piper Jonah Molly Silas Wren Rex Gemma
Vera Abel June Otto Fern Ivan Opal Kurt Dora Abe Faye Gus Lola Hank Nell Ike Pearl Joel Rita Karl Sue Lars Tina
Mark Uma Ned Vicky Pete Wanda Quinn Yara Raj Zara Sean Beth Troy Cara Vince Dina Walt Elsa Xavi Fiona Yuri Gina
Zack Holly Arjun Ines Boris Jill Carl Kate Dev Lara Emil Mona Fred Nadia Glen Olive Hans Priya Igor Rhea Jules Sofia
Kofi Tara Lev Una Marco Viola Nils Willa Oleg Xena Pablo Yvonne Rudy Zelda Stan Amara Tobias Bianca Umar Cora
Victor Delia Wes Edith Yusuf Flora Zane Greta Aldo Heidi Bruno Isla Cyrus Joy Dexter Kira Elias Luna Ford Mabel""".split()
PLACES = """Paris London Tokyo Rome Cairo Lima Oslo Dublin Madrid Berlin Sydney Toronto Boston Chicago Denver Miami
Seattle Dallas Austin Vienna Prague Athens Lisbon Moscow Delhi Mumbai Seoul Beijing Bangkok Manila Nairobi Lagos
Accra Havana Quito Bogota Santiago Montreal Vancouver Phoenix Atlanta Houston Detroit Portland Orlando Memphis
Nashville Helsinki Stockholm Warsaw Budapest Zurich Geneva Milan Naples Venice Florence Hamburg Munich Brussels
Amsterdam Edinburgh Glasgow Cardiff Belfast Perth Auckland Wellington Jakarta Hanoi Dhaka Lahore Tehran Baghdad
Istanbul Ankara Riga Tallinn Vilnius Kyiv Minsk Sofia Bucharest Belgrade Zagreb Ljubljana Krakow Seville Valencia
Porto Marseille Lyon Nice Bordeaux Texas Ohio Kansas Alaska Hawaii Oregon Utah Maine Vermont Iowa Idaho""".split()
FOODS = """pizza pasta soup rice bread cake cookies apples bananas grapes carrots pancakes waffles tacos noodles
sandwiches salad cheese yogurt cereal muffins oranges pears peaches cherries strawberries popcorn pie eggs toast
beans corn chicken fish potatoes plums melon mango kiwi lemons dumplings sushi burgers sausages porridge donuts""".split()
TOYS = ['ball', 'kite', 'doll', 'robot', 'teddy bear', 'train', 'truck', 'puzzle', 'yo-yo', 'drum', 'car', 'boat',
        'plane', 'whistle', 'rocket', 'dinosaur', 'blocks', 'crayons', 'marbles', 'jump rope', 'scooter', 'bike',
        'wagon', 'slinky', 'puppet', 'tea set', 'race car', 'fire truck', 'bunny', 'sailboat']
COLORS = 'red blue green yellow orange purple pink brown black white gray gold silver'.split()
ANIMALS = 'dog cat fish bird rabbit hamster turtle horse parrot frog'.split()
SIBLINGS = 'brother sister cousin friend'.split()
AGES = [str(n) for n in range(3, 13)]
GENERIC_ACKS = ["That's nice!", 'Cool!', 'Oh, I see.', 'How fun!', 'Okay!', 'Wow, that is great.',
                'I like that.', 'Thanks for telling me.', 'That sounds lovely.', 'Neat!']


# TinyChat's own stock answers (its dog is nearly always Max, its boy Tom) must never be probe values,
# or a memorized default would score as a recall hit.
TINYCHAT_DEFAULTS = {'Max', 'Tom', 'Lily', 'Sam', 'Emma', 'Emily', 'Ben', 'Mia'}


def _split(pool, seed):
    pool = sorted(set(pool))
    random.Random(seed).shuffle(pool)
    cut = len(pool) // 5
    probe = [v for v in pool[:cut] if v not in TINYCHAT_DEFAULTS]
    return {'probe': probe, 'train': [v for v in pool if v not in probe]}


POOLS = {'names': _split(NAMES, 1), 'places': _split(PLACES, 2), 'foods': _split(FOODS, 3), 'toys': _split(TOYS, 4)}


def _a(word):
    return ('an ' if word[0] in 'aeiou' else 'a ') + word


_ONSETS = 'b bl br c ch d dr f fl g gr h j k kl l m n p pl pr r s sh sk st t tr v w z'.split()
_VOWELS = 'a e i o u ai ee oo ou y'.split()
_CODAS = ['', '', '', 'n', 'r', 'l', 'm', 's', 'k', 'x', 'nd', 'st']
_PROBE_VALUES = {v.lower() for pools in POOLS.values() for v in pools['probe']}


def invent_word(rng, syllables=None):
    """A pronounceable non-word ('Brimtoo', 'skaxel'); never equal to a probe value."""
    while True:
        n = syllables or rng.choice((2, 2, 3))
        word = ''.join(rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS) for _ in range(n))
        if 4 <= len(word) <= 10 and word not in _PROBE_VALUES:
            return word


def make_fact(slot, rng, pool, invent=0.):
    """-> (statement, echo ack, question, answer, value, accepted answers).

    invent: probability that an open-class value (name, pet, sibling, place, food, toy)
    is a freshly invented word instead of a pool entry. Unbounded values make
    memorizing the pool useless, so the only way to answer is to copy from context.
    """
    names, places = POOLS['names'][pool], POOLS['places'][pool]
    if invent and rng.random() < invent:
        word = invent_word(rng)
        names = places = [word.capitalize()]
        pool_override = word
    else:
        pool_override = None
    if slot == 'name':
        v = rng.choice(names)
        return f'My name is {v}.', f'Nice to meet you, {v}!', 'What is my name?', f'Your name is {v}.', v, [v]
    if slot == 'pet':
        animal, v = rng.choice(ANIMALS), rng.choice(names)
        return (f'I have {_a(animal)} named {v}.', f'{v} is a nice name for {_a(animal)}.',
                f"What is my {animal}'s name?", f"Your {animal}'s name is {v}.", v, [v])
    if slot == 'sibling':
        who, v = rng.choice(SIBLINGS), rng.choice(names)
        return (f'My {who} is called {v}.', f'{v} is a lovely name.', f"What is my {who}'s name?",
                f"Your {who}'s name is {v}.", v, [v])
    if slot == 'color':
        v = rng.choice(COLORS)
        return (f'My favorite color is {v}.', f'{v.capitalize()} is a pretty color.', 'What is my favorite color?',
                f'Your favorite color is {v}.', v, [v])
    if slot == 'place':
        v = rng.choice(places)
        return f'I live in {v}.', f'{v} sounds like a nice place.', 'Where do I live?', f'You live in {v}.', v, [v]
    if slot == 'age':
        v = rng.choice(AGES)
        return f'I am {v} years old.', f'{v} is a fun age!', 'How old am I?', f'You are {v} years old.', v, [v]
    if slot == 'food':
        v = pool_override or rng.choice(POOLS['foods'][pool])
        return f'I ate {v} today.', f'Yum, {v} is tasty.', 'What did I eat today?', f'You ate {v}.', v, [v]
    if slot == 'toy':
        v = pool_override or rng.choice(POOLS['toys'][pool])
        return (f'My favorite toy is {_a(v)}.', f'{_a(v).capitalize()} is a great toy.', 'What is my favorite toy?',
                f'Your favorite toy is {_a(v)}.', v, [v])
    raise ValueError(slot)


SLOTS = ['name', 'pet', 'sibling', 'color', 'place', 'age', 'food', 'toy']


def conversation(rng, filler_turns, pool='train', max_fillers=6, echo_rate=.5, n_facts=None, n_fillers=None,
                 invent=0.):
    """One recall conversation -> (turns, probes) where probes = [(turn index, accepted answers)]."""
    n_facts = n_facts or rng.randint(1, 3)
    slots = rng.sample(SLOTS, n_facts)
    facts = [make_fact(s, rng, pool, invent) for s in slots]
    turns = [(stmt, echo if rng.random() < echo_rate else rng.choice(GENERIC_ACKS))
             for stmt, echo, *_ in facts]
    k = rng.randint(0, max_fillers) if n_fillers is None else n_fillers
    turns += [rng.choice(filler_turns) for _ in range(k)]
    probes = []
    for i in rng.sample(range(n_facts), rng.randint(1, n_facts)):
        _, _, question, answer, _, accepted = facts[i]
        probes.append((len(turns), accepted, slots[i], k))
        turns.append((question, answer))
    return turns, probes


def _filler(path, limit=None):
    turns = []
    with Path(path).open(encoding='utf-8') as file:
        for i, line in enumerate(file):
            turns += [tuple(t) for t in json.loads(line)['turns']]
            if limit and len(turns) >= limit:
                break
    return turns


def main(argv=None):
    import argparse
    from .qa import prepare
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--probe-out', type=Path, required=True)
    parser.add_argument('--tinychat-dir', type=Path, default=Path('data/qa_tinychat'))
    parser.add_argument('--conversations', type=int, default=40000)
    parser.add_argument('--probes', type=int, default=600)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--invent', type=float, default=0.,
                        help='probability an open-class training value is an invented word (round 3: 0.7)')
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    # Distractor turns come from TinyChat's own splits, so no held-out conversation leaks into training.
    train_fill = _filler(args.tinychat_dir / 'train.jsonl', 200000)
    probe_fill = _filler(args.tinychat_dir / 'validation.jsonl')
    convs = [conversation(rng, train_fill, invent=args.invent)[0] for _ in range(args.conversations)]
    manifest = prepare(convs, args.output_dir, validation=1000, train_probe=1000, seed=args.seed,
                       source='synthetic-recall', revision=f'seed{args.seed}-invent{args.invent}')
    # Probe set: held-out values, generic acknowledgements only (no echo to copy from), and a fixed
    # spread of 0..6 distractor turns so accuracy can be read against distance.
    probe_rng = random.Random(args.seed + 1000)
    args.probe_out.parent.mkdir(parents=True, exist_ok=True)
    with args.probe_out.open('w', encoding='utf-8') as file:
        for i in range(args.probes):
            turns, probes = conversation(probe_rng, probe_fill, pool='probe', echo_rate=0., n_facts=probe_rng.randint(1, 3),
                                         n_fillers=i % 7)
            index, accepted, slot, fillers = probes[0]
            file.write(json.dumps({'history': turns[:index], 'question': turns[index][0], 'accepted': accepted,
                                   'slot': slot, 'fillers': fillers}) + '\n')
    print(manifest, args.probe_out)


if __name__ == '__main__':
    main()


# ----------------------------------------------------------------------------- base-LM probes
# Plain-text recall for a pretrained (non-chat) LM, gate G8. Facts use only held-out
# probe-pool values; distractor sentences sit between the facts and the question.
# Text is tokenized at evaluation time with whatever tokenizer the model uses.

FILLER_SENTENCES = [
    'The weather was mild and the sky stayed clear all afternoon.',
    'A small library near the station opens early on weekdays.',
    'Many students prefer to study in the morning when it is quiet.',
    'The river flows slowly past the old stone bridge.',
    'Fresh bread is sold at the market every Saturday.',
    'The museum added a new room for ancient maps last year.',
    'Most trains leave on time unless there is heavy snow.',
    'Bees visit the garden whenever the flowers are in bloom.',
    'The teacher wrote three questions on the board before class.',
    'A long road winds through the hills toward the coast.',
    'Some people like to read a few pages before they sleep.',
    'The bakery on the corner makes a famous lemon tart.',
]
PLAIN_TEMPLATES = {  # slot -> (fact, question, answer prefix)
    'name': ('My name is {v}.', 'What is my name?', 'Your name is'),
    'place': ('I live in {v}.', 'Where do I live?', 'You live in'),
    'food': ('Today I ate {v}.', 'What did I eat today?', 'You ate'),
    'toy': ('My favorite toy is a {v}.', 'What is my favorite toy?', 'Your favorite toy is a'),
    'color': ('My favorite color is {v}.', 'What is my favorite color?', 'Your favorite color is'),
}


def plain_recall_probes(n: int = 200, seed: int = 11, max_fillers: int = 6):
    """-> list of {prompt, accepted, slot, fillers}; the model must continue the answer prefix."""
    rng = random.Random(seed)
    pools = {'name': POOLS['names']['probe'], 'place': POOLS['places']['probe'],
             'food': POOLS['foods']['probe'], 'toy': POOLS['toys']['probe'], 'color': COLORS}
    probes = []
    for i in range(n):
        slots = rng.sample(sorted(PLAIN_TEMPLATES), rng.randint(1, 3))
        values = {s: rng.choice(pools[s]) for s in slots}
        fillers = i % (max_fillers + 1)
        facts = [PLAIN_TEMPLATES[s][0].format(v=values[s]) for s in slots]
        body = ' '.join(facts + [rng.choice(FILLER_SENTENCES) for _ in range(fillers)])
        asked = rng.choice(slots)
        _, question, prefix = PLAIN_TEMPLATES[asked]
        probes.append({'prompt': f'{body}\nQuestion: {question}\nAnswer: {prefix}', 'accepted': [values[asked]],
                       'slot': asked, 'fillers': fillers})
    return probes


def recall_hit(continuation: str, accepted) -> bool:
    words = continuation.strip().split('\n')[0].strip(' .,!')
    return any(words.lower().startswith(a.lower()) for a in accepted)
