"""The creatures that ship with Face Guide GNM (L9.692): one entry each, read by creature_make.py. New code, Apache-2.0.

Units and axes are those of creature_make.py: eye distance of the actor = 1, his mouth at (0, 0, 0), y up, z to the front, x > 0
is mirrored. To add a creature copy the entry that is closest, change it, and run creature_make.py with its name.

solid   the head: ("ball", centre, radii, k), ("bone", a, b, radius a, radius b, k, (width, height)), ("box", centre, half sizes,
        rounding, k), ("cut", centre, radii, k)
eye     at (x, y), size, yaw (to the side), pitch, open (width, height of the lids), tilt (outer corner up), bulge, sunk, and the
        picture: colour, iris, pupil (degrees), shape round / slit / bar / none, white, glow
nose    at (centre of the pad), pad (half width, half height), colour, holes (place of the nostril), hole (size), split (0..1)
mouth   half (half width), y, smile (corners up), bow (the middle hangs down), lip (coloured width), colour, corner (how far the
        opening goes towards the creature's own corners), up (share of the upper lip), reach (how stiff), hard (a beak)
skin    colour, cover fur / feathers / scales / plates / skin / leather / rotten / stone / bone / metal, paint: see body()
inside  teeth, rows (height of the teeth / mouth width, upper and lower), tongue, flesh, ivory
parts   ears, horns, tusks, manes
"""
from __future__ import annotations

from typing import Dict, List

BLACK, PINK = (.07, .055, .055), (.72, .45, .42)
NECK = ("bone", (0, -.2, -2.1), (0, -3.2, -2.5), .95, 1.0, .5)


def canid(skull=1.2, long=.85, wide=.42, high=.40, cheek=1.0) -> List:
    """Dog-like head: round skull, a stop, a straight muzzle, the jaw under it."""
    return [("ball", (0, 1.45, -1.55), (skull, 1.15, 1.35), .1), NECK,
            ("ball", (.55, .75, -1.15), (.62 * cheek, .80, .70), .4),
            ("bone", (0, .85, -.75), (0, .30, long - .22), high * 1.45, high * .86, .35, (wide / high, 1)),
            ("bone", (0, -.10, -1.1), (0, -.14, long - .42), .46, .24, .25, (wide / .30, 1)),
            ("ball", (.17, .12, long - .20), (wide * .62, .20, .26), .10)]


def feline(skull=1.25, long=.42, wide=.50, cheek=1.0, chin=.24) -> List:
    """Cat-like head: round skull, broad cheeks, two whisker pads, a small chin."""
    return [("ball", (0, 1.25, -1.45), (skull, 1.25, 1.35), .1), NECK,
            ("ball", (.62, .55, -1.05), (.72 * cheek, .78, .75), .4),
            ("bone", (0, 1.05, -.45), (0, .55, long - .15), .42, .30, .3, (1.1, 1)),
            ("ball", (wide * .52, .16, long - .22), (wide * .66, .30, .38), .12),
            ("ball", (0, -.18, long - .34), (chin * 1.5, chin, .34), .16)]


def simian(skull=1.2, brow=.16, long=.35, wide=.80, high=.62, jaw=.95) -> List:
    """Ape head: low forehead behind a brow ridge, a broad round muzzle."""
    return [("ball", (0, 1.35, -1.5), (skull, 1.35, 1.35), .1), NECK,
            ("bone", (0, 1.62, -.30), (.85, 1.55, -.62), brow, brow * .8, .25),
            ("ball", (.60, .95, -.85), (.50, .50, .45), .3),
            ("ball", (0, .22, long - .78), (wide, high, .78), .35),
            ("ball", (0, -.35, -.75), (jaw, .55, .80), .3)]


def man(skull=1.18, brow=.10, jaw=.85, chin=.22, cheek=.42, muzzle=.0) -> List:
    """A head close to a human one, for monsters."""
    return [("ball", (0, 1.50, -1.50), (skull, 1.40, 1.45), .1), NECK,
            ("bone", (.10, 1.50, -.20), (.75, 1.52, -.55), brow, brow, .22),
            ("ball", (.66, .78, -.70), (cheek, .36, .42), .3),
            ("ball", (0, .15, -.62 + muzzle), (.66, .62, .62), .35),
            ("bone", (.60, .62, -.92), (jaw * .45, -.50, -.72), .42, .36, .3),                       # from the cheek to the jaw
            ("ball", (0, -.48, -.66), (jaw * .92, .42, .62), .35), ("ball", (0, -.58, -.20 + muzzle * .5), (chin * 1.3, chin, .22), .35)]


def hoofed(skull=.95, long=.80, wide=.50, high=.42, drop=.0, bridge=.50, eye_w=.75) -> List:
    """Long face that falls forward from the forehead to a broad soft muzzle."""
    return [("ball", (0, 1.95, -1.45), (skull, .95, 1.15), .1), NECK,
            ("ball", (eye_w * .8, 1.55, -1.0), (.42, .50, .55), .35), ("ball", (.35, .55, -1.15), (.62, .95, .70), .4),
            ("bone", (0, 1.85, -.72), (0, .48 - drop, long - .45), bridge, high * .9, .35, (1.05, 1)),
            ("ball", (0, .20 - drop, long - .48), (wide, high, .46), .22),
            ("bone", (0, .1, -1.1), (0, -.22, long - .62), .50, .28, .25, (wide / .36, 1))]


def ear(at, height, width, colour, inside=(.62, .44, .40), **k) -> Dict:
    look = {n: k.pop(n) for n in ("tip_colour", "tuft", "tuft_colour", "fur") if n in k}
    if "tip_colour" in look:
        look["tip"] = look.pop("tip_colour")
    return dict(type="ear", at=at, height=height, width=width, look=dict(colour=colour, inside=inside, **look), **k)


def horn(path, radius, colour=(.30, .26, .22), tip=(.12, .10, .09), rings=0, **k) -> Dict:
    return dict(type="horn", path=path, radius=radius, look=dict(colour=colour, tip=tip, rings=rings, wet=k.pop("wet", .12)), **k)


def tusk(hang, path, radius, colour=(.86, .80, .66)) -> Dict:
    return dict(type="tusk", hang=hang, path=path, radius=radius, look=dict(colour=colour, tip=colour, wet=.2))


def mane(outer, colour, tip, centre=(0, 1.0), z=-1.5, wave=.07, **k) -> Dict:
    return dict(type="mane", centre=centre, inner=(.55, .7), outer=outer, z=z, wave=wave, look=dict(colour=colour, tip=tip), **k)


SET: Dict[str, Dict] = {}

# ── apes and monkeys ────────────────────────────────────────────────────────────────────────────────────────────────
_APE_EYE = dict(at=(.44, 1.22), size=.80, sunk=.06, open=(.95, .95), colour=(.34, .18, .08), iris=46, pupil=17, white=(.36, .26, .20), lid=(.05, .04, .04))

SET["chimpanzee"] = dict(
    name="Chimpanzee", group="apes", quality="high", solid=simian(1.15, .17, .42, .84, .60), eye=_APE_EYE,
    nose=dict(at=(0, .78, .12), holes=(.13, .70), hole=(.085, .05), hole_tilt=-20),
    mouth=dict(half=.66, smile=.10, lip=.05, colour=(.20, .13, .12), flesh=.12),
    skin=dict(colour=(.10, .085, .08), cover="fur", hair=.30, paint=[
        ("bald", (0, .70, .0), (.95, 1.0, .9), .18), ("blob", (.40, .29, .24), (0, .70, .1), (.92, 1.0, 1.0), .14),
        ("blob", (.56, .42, .35), (0, .12, .2), (.72, .46, .9), .35), ("blob", (.24, .17, .15), (.44, 1.22, -.2), (.34, .26, .5), .4),
        ("line", (.20, .14, .12), [(.40, .88, .05), (.62, .55, .0), (.80, .20, -.3)], .035, .03)]),
    inside=dict(teeth="carnivore", rows=(.10, .09)),
    parts=[ear((1.02, 1.05, -1.35), .75, .75, (.34, .25, .21), (.50, .36, .30), tip=0., lean=62, turn=8, tuft=0., fur=.3)])

SET["gorilla"] = dict(
    name="Gorilla", group="apes", quality="high", solid=simian(1.18, .24, .34, .86, .60, 1.05) + [("ball", (0, 2.45, -1.6), (.62, .62, .9), .4)],
    eye={**_APE_EYE, "size": .74, "sunk": .10, "at": (.42, 1.22)},
    over=[("ball", (.17, .80, .02), (.20, .16, .18), .12)],
    nose=dict(at=(0, .82, .15), pad=(.34, .20), colour=(.085, .08, .085), wet=.14, holes=(.17, .76), hole=(.10, .075), hole_tilt=-15),
    mouth=dict(half=.66, smile=.04, lip=.05, colour=(.09, .075, .075), flesh=.12),
    skin=dict(colour=(.085, .08, .08), cover="fur", hair=.26, wet=.06, paint=[
        ("bald", (0, .62, .1), (.92, 1.05, .9), .2), ("blob", (.15, .14, .145), (0, .62, .1), (.92, 1.05, 1.), .2),
        ("blob", (.21, .195, .195), (0, .18, .2), (.62, .34, .8), .4), ("blob", (.30, .19, .12), (0, 2.5, -1.2), (.7, .6, 1.), .6)]),
    inside=dict(teeth="carnivore", rows=(.12, .11)),
    parts=[ear((1.05, 1.10, -1.55), .42, .42, (.12, .11, .11), (.16, .14, .14), tip=0., lean=70, tuft=0., fur=.3)])

SET["orangutan"] = dict(
    name="Orangutan", group="apes", quality="high", solid=simian(1.12, .11, .44, .86, .70, .9) + [("ball", (1.15, .95, -1.0), (.52, .95, .30), .25)],
    eye={**_APE_EYE, "size": .70, "at": (.34, 1.30)},
    nose=dict(at=(0, .88, .05), holes=(.09, .82), hole=(.055, .04), hole_tilt=-20),
    mouth=dict(half=.66, smile=.13, lip=.05, colour=(.26, .17, .15), flesh=.12),
    skin=dict(colour=(.55, .24, .09), cover="fur", hair=.42, vary=.2, paint=[
        ("bald", (0, .78, -.1), (1.45, 1.05, 1.1), .12), ("blob", (.27, .20, .18), (0, .80, -.1), (1.50, 1.05, 1.1), .12),
        ("blob", (.42, .32, .28), (0, .15, .2), (.66, .42, .8), .4), ("blob", (.50, .36, .30), (.34, 1.30, -.1), (.26, .17, .4), .4)]),
    inside=dict(teeth="carnivore", rows=(.10, .09)),
    parts=[mane((1.75, 1.75, 2.1), (.50, .21, .08), (.70, .34, .12), centre=(0, .9), z=-1.9, wave=.09)])

SET["macaque"] = dict(
    name="Monkey (macaque)", group="apes", quality="high", solid=simian(1.08, .12, .40, .62, .46, .75), eye={**_APE_EYE, "size": .86, "at": (.42, 1.20), "colour": (.55, .34, .12)},
    nose=dict(at=(0, .66, .2), holes=(.07, .58), hole=(.05, .03), hole_tilt=35),
    mouth=dict(half=.50, smile=.07, lip=.045, colour=(.42, .24, .22), flesh=.10),
    skin=dict(colour=(.50, .41, .29), cover="fur", hair=.24, paint=[
        ("bald", (0, .72, .1), (.70, .90, .9), .16), ("blob", (.74, .50, .43), (0, .72, .1), (.72, .88, .9), .14),
        ("blob", (.80, .74, .62), (0, -.35, -.3), (1.1, .55, 1.), .4), ("blob", (.62, .36, .32), (.42, 1.20, -.2), (.27, .2, .5), .4)]),
    inside=dict(teeth="carnivore", rows=(.11, .10)),
    parts=[ear((1.0, 1.10, -1.35), .55, .55, (.62, .42, .36), (.70, .46, .40), tip=.15, lean=68, tuft=.2, fur=.3)])

SET["mandrill"] = dict(
    name="Mandrill", group="apes", quality="high", solid=simian(1.08, .16, .75, .66, .52, .8) + [("bone", (.26, 1.05, -.20), (.24, .52, .52), .24, .20, .18)],
    eye={**_APE_EYE, "size": .70, "at": (.36, 1.42), "colour": (.60, .36, .12)},
    nose=dict(at=(0, .60, .78), pad=(.21, .13), colour=(.78, .14, .10), wet=.15, holes=(.10, .58), hole=(.065, .05), hole_tilt=10),
    mouth=dict(half=.56, smile=.08, lip=.05, colour=(.40, .20, .20), flesh=.12),
    skin=dict(colour=(.34, .30, .20), cover="fur", hair=.30, paint=[
        ("bald", (0, .75, .4), (.62, .85, 1.), .15), ("blob", (.26, .22, .22), (0, .80, .3), (.62, .9, 1.1), .15),
        ("blob", (.26, .46, .82), (.30, .88, .2), (.26, .48, .9), .22), ("stripes", (.12, .22, .50), 7, .35, (.34, .88, .2), (.26, .46, .9), "side"),
        ("blob", (.80, .15, .10), (0, 1.0, .2), (.12, .75, .9), .35), ("blob", (.82, .72, .50), (0, -.45, .1), (.9, .5, 1.1), .35)]),
    inside=dict(teeth="carnivore", rows=(.17, .13)),
    parts=[mane((1.55, 1.75, 1.75), (.36, .31, .20), (.66, .58, .42), centre=(0, .9), z=-1.8)])

# ── cats ────────────────────────────────────────────────────────────────────────────────────────────────────────────
_CAT_EYE = dict(at=(.52, 1.20), size=.92, yaw=12, open=(1.05, 1.15), tilt=16, iris=58, pupil=17, liner=.07, sunk=.03)
_CAT_MOUTH = dict(half=.50, smile=-.13, power=1.4, bow=.0, lip=.045, colour=BLACK)
_CAT_IN = dict(teeth="carnivore", rows=(.19, .16), tongue=(.72, .38, .38))


def _pads(c, chin=None):
    return [("blob", c, (.28, .16, .30), (.40, .30, .5), .3), ("blob", chin or c, (0, -.32, .1), (.55, .32, .8), .3), ("blob", c, (.52, 1.48, -.3), (.24, .12, .4), .4),
            ("blob", c, (.56, .96, -.2), (.28, .11, .4), .4)]


SET["lion"] = dict(
    name="Lion", group="cats", solid=feline(1.15, .62, .56, .85, .28) + [("bone", (0, 1.35, -.35), (0, .75, .35), .38, .34, .25, (1.1, 1))],
    eye={**_CAT_EYE, "size": .74, "at": (.50, 1.30), "colour": (.78, .52, .16), "pupil": 14},
    nose=dict(at=(0, .62, .62), pad=(.25, .15), colour=(.40, .22, .19), wet=.16, taper=.45, holes=(.14, .58), hole=(.075, .04), split=.8),
    mouth={**_CAT_MOUTH, "half": .56}, skin=dict(colour=(.68, .49, .27), cover="fur", hair=.10, paint=_pads((.90, .83, .70)) + [
        ("blob", (.55, .36, .18), (0, 1.1, .1), (.26, .7, .9), .5), ("line", (.25, .15, .10), [(.30, 1.16, 0.), (.33, .95, .2)], .05)]),
    inside=_CAT_IN, parts=[
        mane((2.20, 2.05, 2.45), (.25, .12, .055), (.44, .25, .10), centre=(0, .95), z=-1.35, wave=.10),
        mane((1.72, 1.62, 1.75), (.48, .27, .10), (.68, .43, .18), centre=(0, .95), z=-1.0, wave=.10),
        ear((.86, 2.0, -.95), .55, .62, (.62, .42, .22), (.74, .62, .46), tip=.05, lean=32, tuft=.9, tuft_colour=(.86, .76, .58))])

SET["tiger"] = dict(
    name="Tiger", group="cats", solid=feline(1.25, .56, .56, 1.0, .27), eye={**_CAT_EYE, "size": .78, "at": (.50, 1.28), "colour": (.84, .66, .22), "pupil": 13},
    nose=dict(at=(0, .60, .54), pad=(.23, .14), colour=(.74, .40, .36), wet=.15, taper=.45, holes=(.13, .56), hole=(.07, .035), split=.8),
    mouth={**_CAT_MOUTH, "half": .55}, skin=dict(colour=(.84, .47, .15), cover="fur", hair=.12, paint=_pads((.95, .92, .85)) + [
        ("blob", (.94, .90, .83), (.95, .45, -.7), (.42, .55, .6), .35),
        ("stripes", (.05, .04, .04), 2.6, .34, (0, 2.05, -.6), (.95, .85, 1.3), "up"), ("stripes", (.05, .04, .04), 2.3, .36, (1.15, .75, -.9), (.62, 1.1, 1.1), "out")]),
    inside=_CAT_IN, parts=[ear((.88, 2.0, -1.10), .58, .66, (.10, .08, .07), (.80, .72, .62), tip=.05, lean=28, tuft=.9, tuft_colour=(.94, .90, .82))])

SET["leopard"] = dict(
    name="Leopard", group="cats", solid=feline(1.18, .50, .52, .9), eye={**_CAT_EYE, "size": .84, "colour": (.66, .64, .30), "pupil": 14},
    nose=dict(at=(0, .58, .48), pad=(.20, .12), colour=(.55, .28, .25), wet=.15, taper=.45, holes=(.11, .55), hole=(.06, .032), split=.8),
    mouth=_CAT_MOUTH, skin=dict(colour=(.80, .59, .32), cover="fur", hair=.09, paint=_pads((.94, .89, .78)) + [
        ("spots", (.07, .05, .04), .17, .40, (0, 1.9, -.9), (1.5, 1.1, 1.6), None), ("spots", (.07, .05, .04), .24, .44, (1.15, .7, -1.0), (.62, 1.0, 1.0), (.66, .42, .18)),
        ("spots", (.10, .07, .06), .085, .34, (.34, .16, .3), (.24, .16, .4), None)]),
    inside=_CAT_IN, parts=[ear((.85, 1.98, -1.10), .52, .60, (.12, .09, .07), (.76, .66, .54), tip=.05, lean=30, tuft=.8, tuft_colour=(.90, .84, .72))])

SET["black_panther"] = dict(
    name="Black panther", group="cats", solid=feline(1.18, .50, .52, .9), eye={**_CAT_EYE, "size": .84, "colour": (.74, .78, .22), "pupil": 14},
    nose=dict(at=(0, .58, .48), pad=(.20, .12), colour=(.10, .085, .085), wet=.25, taper=.45, holes=(.11, .55), hole=(.06, .032), split=.8),
    mouth=_CAT_MOUTH, skin=dict(colour=(.115, .11, .12), cover="fur", hair=.10, wet=.10, paint=[
        ("spots", (.055, .05, .055), .2, .42, (0, 1.2, -.9), (1.6, 1.8, 1.6), (.10, .09, .10)), ("blob", (.20, .185, .19), (.28, .16, .3), (.38, .28, .5), .4)]),
    inside=_CAT_IN, parts=[ear((.85, 1.98, -1.10), .52, .60, (.09, .085, .09), (.24, .19, .19), tip=.05, lean=30, tuft=.5, tuft_colour=(.20, .18, .18))])

SET["cheetah"] = dict(
    name="Cheetah", group="cats", solid=feline(1.05, .42, .44, .8, .22), eye={**_CAT_EYE, "size": .92, "at": (.47, 1.22), "colour": (.80, .50, .14), "pupil": 17},
    nose=dict(at=(0, .55, .42), pad=(.18, .12), colour=(.10, .08, .08), wet=.25, taper=.4, holes=(.10, .52), hole=(.05, .03), split=.8),
    mouth={**_CAT_MOUTH, "half": .45}, skin=dict(colour=(.82, .64, .38), cover="fur", hair=.08, paint=_pads((.95, .91, .82)) + [
        ("spots", (.07, .05, .04), .16, .36, (0, 1.9, -.9), (1.5, .85, 1.6), None), ("spots", (.07, .05, .04), .17, .34, (1.05, .6, -1.0), (.5, .9, .9), None),
        ("line", (.05, .04, .04), [(.27, 1.08, .0), (.20, .80, .0), (.27, .46, .0), (.36, .16, .0)], .032, 0, True)]),
    inside=_CAT_IN, parts=[ear((.80, 1.95, -1.15), .42, .55, (.16, .12, .10), (.80, .70, .54), tip=.02, lean=36, tuft=.8, tuft_colour=(.90, .82, .66))])

SET["house_cat"] = dict(
    name="House cat", group="cats", solid=feline(1.20, .22, .34, .92, .17), eye=dict(at=(.52, 1.10), size=1.25, yaw=12, open=(1.0, 1.35), tilt=14, colour=(.55, .68, .25), iris=64, pupil=26, shape="slit", liner=.055),
    nose=dict(at=(0, .46, .26), pad=(.105, .075), colour=(.78, .47, .44), wet=.12, taper=.6, holes=(.055, .44), hole=(.028, .018), split=.8),
    mouth=dict(half=.36, smile=-.06, power=1.3, lip=.03, colour=(.20, .12, .12)),
    skin=dict(colour=(.50, .43, .35), cover="fur", hair=.16, paint=_pads((.90, .87, .80)) + [
        ("stripes", (.14, .11, .09), 2.9, .34, (0, 2.0, -.7), (.62, .75, 1.2), "side"), ("stripes", (.14, .11, .09), 2.2, .32, (1.10, .8, -.9), (.60, .75, 1.0), "out")]),
    inside=dict(teeth="carnivore", rows=(.19, .15), tongue=(.80, .46, .46)),
    parts=[ear((.72, 1.85, -1.0), 1.0, .86, (.42, .35, .28), (.80, .56, .50), tip=1., round_=.85, lean=17, turn=10, tuft=.7, tuft_colour=(.88, .84, .76))])

# ── dogs, bears ─────────────────────────────────────────────────────────────────────────────────────────────────────
SET["wolf"] = dict(
    name="Wolf", group="dogs", solid=canid(1.15, .95, .40, .40, 1.1),
    over=[("bone", (.22, 1.66, -.40), (.72, 1.86, -.75), .09, .07, .25), ("ball", (0, .50, .88), (.19, .14, .14), .08)],
    eye=dict(at=(.55, 1.36), size=.82, yaw=20, open=(1.05, .95), tilt=22, colour=(.84, .62, .20), iris=56, pupil=15, liner=.075),
    nose=dict(at=(0, .50, .98), pad=(.19, .14), colour=(.06, .055, .06), holes=(.10, .48), hole=(.055, .04), split=.9),
    mouth=dict(half=.50, smile=.10, lip=.05, colour=BLACK),
    skin=dict(colour=(.42, .39, .36), cover="fur", hair=.24, paint=[
        ("blob", (.84, .80, .73), (.42, .15, .2), (.62, .36, 1.0), .35), ("blob", (.80, .76, .70), (.95, .55, -.8), (.42, .55, .8), .4),
        ("blob", (.84, .80, .74), (0, -.45, .2), (.8, .5, 1.2), .3), ("blob", (.20, .18, .17), (0, 2.1, -.9), (.5, .75, .9), .5),
        ("blob", (.28, .24, .22), (0, .85, .3), (.20, .6, .9), .4), ("blob", (.66, .60, .52), (.48, 1.68, -.5), (.24, .11, .5), .6)]),
    inside=dict(teeth="carnivore", rows=(.17, .14)),
    parts=[mane((1.55, 1.35, 1.9), (.36, .33, .30), (.70, .66, .60), centre=(0, .8), z=-1.7, wave=.10),
           ear((.66, 2.0, -1.1), 1.05, .80, (.28, .25, .23), (.66, .56, .48), tip=1., round_=.75, lean=12, turn=10, tuft=.9, tuft_colour=(.80, .76, .68))])

SET["german_shepherd"] = dict(
    name="Shepherd dog", group="dogs", solid=canid(1.08, 1.0, .38, .38, .95),
    over=[("ball", (0, .48, .93), (.19, .14, .14), .08)],
    eye=dict(at=(.50, 1.36), size=.84, yaw=18, open=(1., 1.05), tilt=14, colour=(.36, .19, .08), iris=62, pupil=22, liner=.07),
    nose=dict(at=(0, .48, 1.03), pad=(.19, .14), colour=(.055, .05, .055), holes=(.10, .46), hole=(.055, .04), split=.9),
    mouth=dict(half=.48, smile=.12, lip=.055, colour=BLACK),
    skin=dict(colour=(.66, .44, .23), cover="fur", hair=.16, paint=[
        ("blob", (.085, .07, .065), (0, .42, .6), (.46, .62, .95), .22), ("blob", (.10, .08, .07), (0, 2.1, -.9), (.75, .75, 1.), .4),
        ("blob", (.10, .08, .07), (0, 1.25, 0.), (.24, .6, .6), .4), ("blob", (.13, .10, .08), (1.1, 1.3, -1.2), (.35, .8, .6), .5)]),
    inside=dict(teeth="carnivore", rows=(.16, .13)),
    parts=[ear((.60, 2.0, -1.1), 1.30, .78, (.20, .14, .10), (.62, .44, .36), tip=1., round_=.72, lean=8, turn=10, tuft=.5, tuft_colour=(.60, .46, .32))])

SET["golden_dog"] = dict(
    name="Golden dog", group="dogs", solid=canid(1.18, .80, .46, .42, .9),
    over=[("ball", (0, .50, .74), (.21, .15, .14), .08)],
    eye=dict(at=(.50, 1.25), size=.92, yaw=14, open=(1., 1.15), tilt=-4, colour=(.24, .12, .05), iris=70, pupil=26, liner=.065),
    nose=dict(at=(0, .50, .84), pad=(.21, .15), colour=(.07, .06, .06), holes=(.11, .48), hole=(.06, .04), split=.9),
    mouth=dict(half=.54, smile=.16, lip=.06, colour=(.10, .07, .07)),
    skin=dict(colour=(.80, .60, .35), cover="fur", hair=.26, paint=[
        ("blob", (.90, .76, .55), (0, .2, .3), (.62, .5, 1.0), .5), ("blob", (.88, .74, .54), (0, 1.5, -.3), (.35, .6, .7), .6)]),
    inside=dict(teeth="carnivore", rows=(.13, .11), tongue=(.80, .46, .45)),
    parts=[ear((.86, 1.85, -1.0), 1.55, .92, (.70, .48, .25), (.66, .45, .24), tip=.1, lean=150, turn=12, back=-6, tuft=0., fur=1.4)])

SET["bulldog"] = dict(
    name="Bulldog", group="dogs", solid=[("ball", (0, 1.30, -1.35), (1.30, 1.20, 1.25), .1), NECK, ("ball", (.72, .45, -.85), (.72, .72, .70), .4),
        ("ball", (.36, .22, -.20), (.46, .42, .42), .14), ("ball", (.62, -.10, -.35), (.30, .42, .36), .12), ("ball", (0, -.28, -.05), (.52, .24, .42), .12),
        ("bone", (0, .88, -.20), (.42, .68, -.15), .12, .12, .10), ("bone", (.18, 1.72, -.28), (.62, 1.62, -.45), .11, .10, .12)],
    eye=dict(at=(.56, 1.18), size=.95, yaw=14, open=(1., 1.1), tilt=-8, colour=(.26, .13, .06), iris=60, pupil=24, liner=.07, white=(.78, .70, .66)),
    nose=dict(at=(0, .72, .10), pad=(.27, .19), colour=(.06, .055, .06), holes=(.13, .70), hole=(.07, .045), split=1.),
    mouth=dict(half=.64, smile=-.22, power=1.6, lip=.06, colour=(.12, .08, .08)),
    skin=dict(colour=(.90, .84, .75), cover="fur", hair=.06, amount=.7, paint=[
        ("blob", (.68, .44, .26), (.85, 1.25, -.6), (.60, .95, .9), .25), ("blob", (.87, .76, .68), (.36, .30, .2), (.30, .22, .4), .6),
        ("line", (.42, .27, .21), [(0, .96, .0), (.32, .82, .06), (.60, .50, .0), (.86, .02, -.3)], .045, .10), ("line", (.48, .31, .24), [(0, 1.45, -.1), (.35, 1.52, -.2)], .035, .08)]),
    inside=dict(teeth="carnivore", rows=(.07, .09), tongue=(.80, .46, .45)),
    parts=[ear((.92, 2.0, -1.0), .75, .62, (.62, .40, .24), (.66, .44, .38), tip=.6, lean=70, fold=100, turn=20, tuft=0.), tusk("l7", [(0, -.05, .05), (0, .13, .05)], [.05, .035, .01]), ])

SET["fox"] = dict(
    name="Fox", group="dogs", solid=canid(1.10, .85, .27, .28, 1.15),
    over=[("ball", (0, .38, .82), (.13, .10, .10), .06)],
    eye=dict(at=(.50, 1.18), size=.82, yaw=20, open=(1.05, 1.), tilt=24, colour=(.84, .54, .14), iris=58, pupil=17, shape="slit", liner=.07),
    nose=dict(at=(0, .38, .90), pad=(.13, .10), colour=(.06, .05, .05), holes=(.07, .37), hole=(.04, .028), split=.7),
    mouth=dict(half=.38, smile=.10, lip=.035, colour=BLACK),
    skin=dict(colour=(.80, .38, .13), cover="fur", hair=.20, paint=[
        ("blob", (.95, .92, .86), (.78, .35, -.5), (.62, .48, .9), .22), ("blob", (.95, .92, .86), (0, -.1, .4), (.42, .24, 1.1), .25),
        ("line", (.20, .11, .07), [(.36, 1.02, .0), (.22, .60, .45)], .06), ("blob", (.72, .31, .10), (0, 1.3, .0), (.24, .8, .9), .5)]),
    inside=dict(teeth="carnivore", rows=(.16, .13)),
    parts=[mane((1.6, 1.2, 1.5), (.78, .42, .20), (.94, .88, .80), centre=(0, .55), z=-1.5, wave=.09),
           ear((.70, 1.85, -1.1), 1.30, .95, (.08, .06, .055), (.84, .74, .62), tip=1., round_=.8, lean=16, turn=10, tuft=.8, tuft_colour=(.94, .90, .82))])

SET["hyena"] = dict(
    name="Hyena", group="dogs", solid=canid(1.12, .70, .46, .44, 1.05), over=[("ball", (0, .55, .64), (.21, .15, .14), .08)],
    eye=dict(at=(.52, 1.30), size=.78, yaw=18, open=(1., 1.), tilt=8, colour=(.30, .17, .08), iris=62, pupil=22, liner=.07),
    nose=dict(at=(0, .55, .74), pad=(.22, .15), colour=(.06, .055, .055), holes=(.12, .53), hole=(.06, .045), split=.8),
    mouth=dict(half=.54, smile=.13, lip=.06, colour=BLACK),
    skin=dict(colour=(.56, .46, .33), cover="fur", hair=.20, paint=[
        ("blob", (.14, .11, .09), (0, .30, .5), (.58, .52, .8), .35), ("spots", (.17, .12, .09), .30, .36, (1.0, .9, -1.1), (.8, 1.2, 1.), None)]),
    inside=dict(teeth="carnivore", rows=(.15, .14)),
    parts=[ear((.80, 1.95, -1.15), .85, .80, (.34, .26, .19), (.46, .33, .27), tip=.05, lean=24, turn=8, tuft=.4, tuft_colour=(.62, .52, .40)),
           mane((.75, 2.35, .6), (.24, .18, .13), (.44, .34, .24), centre=(0, 1.1), z=-1.6, wave=.12)])


def _bear(colour, muzzle, eye_patch=None, wide=.52, **k):
    c = np_scale(colour, .8)
    return dict(
        group="bears", solid=canid(1.32, .68, wide, .42, 1.25), over=[("ball", (0, .55, .62), (.22, .15, .14), .08)],
        eye=dict(at=(.46, 1.28), size=.60, yaw=10, open=(1.05, 1.15), tilt=4, colour=(.22, .11, .05), iris=75, pupil=28, liner=.06),
        nose=dict(at=(0, .55, .72), pad=(.23, .15), colour=(.055, .05, .055), holes=(.12, .53), hole=(.06, .045), split=.7),
        mouth=dict(half=.52, smile=.06, lip=.05, colour=BLACK),
        skin=dict(colour=colour, cover="fur", hair=.26, paint=[("blob", muzzle, (0, .32, .5), (.58, .52, .75), .3)] + (eye_patch or [])),
        inside=dict(teeth="carnivore", rows=(.15, .13)), parts=[
            mane((1.80, 1.45, 1.9), c, np_scale(colour, 1.25), centre=(0, .8), z=-1.8, wave=.06), ear((1.0, 2.05, -1.25), .55, .62, c, np_scale(colour, .55), tip=0., lean=36, tuft=.7, tuft_colour=colour)], **k)


def np_scale(c, k):
    return tuple(min(1., x * k) for x in c)


SET["brown_bear"] = {**_bear((.36, .23, .14), (.56, .41, .28)), "name": "Brown bear"}
SET["polar_bear"] = {**_bear((.90, .87, .79), (.93, .90, .84), wide=.48), "name": "Polar bear"}
SET["panda"] = {**_bear((.93, .91, .87), (.94, .92, .89), [("blob", (.055, .05, .05), (.52, 1.22, -.2), (.30, .36, .6), .16)], wide=.50), "name": "Panda"}
SET["panda"]["parts"][1]["look"].update(colour=(.06, .055, .055), inside=(.05, .045, .045), tuft_colour=(.08, .07, .07))

# ── hoofed animals, pig, elephant ───────────────────────────────────────────────────────────────────────────────────
_SIDE_EYE = dict(at=(.80, 1.72), size=1.0, yaw=48, open=(1.1, 1.15), tilt=0, colour=(.20, .11, .05), iris=74, pupil=30, shape="bar", liner=.075)

SET["horse"] = dict(
    name="Horse", group="hoofed", solid=hoofed(.88, .92, .46, .42, .05, .42, .72), eye=_SIDE_EYE,
    over=[("ball", (.27, .46, .68), (.15, .17, .18), .12)],
    nose=dict(at=(0, .50, .82), holes=(.24, .48), hole=(.085, .13), hole_tilt=-28),
    mouth=dict(half=.46, y=-.06, smile=.05, lip=.06, colour=(.17, .12, .11)),
    skin=dict(colour=(.36, .19, .10), cover="fur", hair=.05, wet=.07, amount=.6, paint=[
        ("blob", (.12, .09, .085), (0, .12, .75), (.62, .42, .6), .4), ("blob", (.92, .89, .84), (0, 1.55, .0), (.17, .75, 1.), .15)]),
    inside=dict(teeth="grass", rows=(.16, .15), ivory=(.80, .72, .52)),
    parts=[ear((.48, 2.62, -1.3), .85, .42, (.30, .16, .09), (.40, .28, .22), tip=.9, round_=.6, lean=8, tuft=.4, tuft_colour=(.34, .20, .12)),
           mane((.62, 1.05, .5), (.09, .06, .05), (.16, .10, .08), centre=(0, 2.1), z=-1.2, wave=.16)])

SET["zebra"] = dict(
    name="Zebra", group="hoofed", solid=hoofed(.90, .90, .46, .42, .05, .44, .72), eye=_SIDE_EYE, over=[("ball", (.27, .46, .66), (.15, .17, .18), .12)],
    nose=dict(at=(0, .50, .80), holes=(.24, .48), hole=(.08, .12), hole_tilt=-28),
    mouth=dict(half=.46, y=-.06, smile=.05, lip=.06, colour=(.10, .08, .08)),
    skin=dict(colour=(.91, .89, .84), cover="fur", hair=.05, amount=.6, paint=[
        ("stripes", (.06, .05, .05), 4.0, .46, (0, 1.9, -.4), (.55, 1.25, 1.6), "side"), ("stripes", (.06, .05, .05), 3.0, .46, (.95, 1.0, -.7), (.62, 1.3, 1.2), "up"),
        ("blob", (.10, .085, .085), (0, .18, .75), (.62, .46, .6), .25)]),
    inside=dict(teeth="grass", rows=(.16, .15), ivory=(.80, .72, .52)),
    parts=[ear((.50, 2.62, -1.3), .85, .52, (.80, .78, .74), (.30, .26, .24), tip=.5, lean=10, tuft=.6, tuft_colour=(.85, .83, .78), tip_colour=(.08, .07, .07)),
           mane((.42, 1.20, .5), (.10, .08, .08), (.85, .82, .76), centre=(0, 2.1), z=-1.4, wave=.05)])

SET["cow"] = dict(
    name="Cow", group="hoofed", solid=hoofed(1.05, .78, .62, .44, .0, .54, .85), eye={**_SIDE_EYE, "at": (.90, 1.66)},
    nose=dict(at=(0, .52, .68), pad=(.44, .23), colour=(.74, .50, .46), wet=.24, taper=.15, holes=(.29, .53), hole=(.10, .07), hole_tilt=30),
    mouth=dict(half=.56, y=-.04, smile=.04, lip=.07, colour=(.62, .42, .39)),
    skin=dict(colour=(.94, .92, .88), cover="fur", hair=.08, amount=.7, paint=[("blob", (.085, .07, .065), (.85, 1.45, -.6), (.62, 1.25, 1.1), .12)]),
    inside=dict(teeth="cud", rows=(.07, .12), tongue=(.50, .33, .34), ivory=(.82, .76, .60)),
    parts=[ear((1.02, 2.0, -1.35), 1.05, .62, (.09, .075, .07), (.72, .52, .46), tip=.25, lean=94, turn=14, tuft=.6, tuft_colour=(.20, .17, .15)),
           horn([(.62, 2.55, -1.4), (.98, 2.75, -1.35), (1.18, 3.10, -1.2)], [.15, .12, .03], (.74, .68, .56), (.20, .17, .15))])

SET["bull"] = dict(
    name="Bull", group="hoofed", solid=hoofed(1.18, .74, .66, .46, .0, .60, .90) + [("ball", (0, 2.45, -1.0), (.62, .42, .45), .3)], eye={**_SIDE_EYE, "at": (.92, 1.62), "size": .9, "heavy": 1},
    nose=dict(at=(0, .52, .64), pad=(.45, .24), colour=(.11, .09, .09), wet=.30, taper=.15, holes=(.30, .53), hole=(.11, .075), hole_tilt=30),
    mouth=dict(half=.58, y=-.04, smile=.03, lip=.07, colour=(.13, .10, .10)),
    skin=dict(colour=(.16, .10, .075), cover="fur", hair=.10, wet=.06, paint=[("blob", (.24, .15, .10), (0, 2.4, -.7), (.62, .5, .8), .5), ("blob", (.46, .36, .28), (0, .40, .6), (.66, .42, .5), .3)]),
    inside=dict(teeth="cud", rows=(.07, .12), tongue=(.50, .33, .34)),
    parts=[ear((1.10, 1.95, -1.4), .95, .55, (.14, .09, .07), (.34, .22, .18), tip=.25, lean=100, turn=14, tuft=.4, tuft_colour=(.20, .13, .10)),
           horn([(.72, 2.45, -1.35), (1.45, 2.55, -1.2), (1.85, 2.95, -.85), (1.80, 3.45, -.65)], [.22, .19, .13, .03], (.80, .74, .62), (.10, .08, .07))])

SET["goat"] = dict(
    name="Goat", group="hoofed", solid=hoofed(.88, .70, .38, .36, .0, .42, .74), eye={**_SIDE_EYE, "at": (.76, 1.62), "size": .9, "colour": (.84, .64, .26), "iris": 62, "pupil": 24},
    nose=dict(at=(0, .44, .58), pad=(.17, .12), colour=(.60, .42, .38), wet=.10, holes=(.15, .44), hole=(.085, .035), hole_tilt=38, split=.6),
    mouth=dict(half=.38, y=-.02, smile=.06, lip=.04, colour=(.36, .24, .22)),
    skin=dict(colour=(.88, .84, .76), cover="fur", hair=.16, paint=[("blob", (.40, .25, .15), (.55, 1.2, -.4), (.32, 1.1, 1.), .3), ("blob", (.62, .46, .34), (0, 2.3, -.8), (.5, .4, .8), .5)]),
    inside=dict(teeth="cud", rows=(.07, .13)),
    parts=[ear((.88, 1.95, -1.3), 1.10, .42, (.52, .36, .24), (.72, .54, .48), tip=.3, lean=108, turn=20, tuft=.3),
           horn([(.34, 2.60, -1.1), (.48, 3.15, -1.25), (.72, 3.65, -1.7)], [.18, .14, .03], (.48, .40, .32), (.22, .18, .15), rings=9),
           dict(type="ear", hang="l14", at=(0, -.16, -.10), height=1.10, width=.46, lean=180, tip=.9, cup=.1, look=dict(colour=(.84, .79, .70), inside=(.80, .74, .64), tuft=0., fur=2.))])

SET["ram"] = dict(
    name="Ram", group="hoofed", solid=hoofed(.95, .66, .42, .38, .0, .50, .78) + [("bone", (0, 1.7, -.35), (0, .9, .10), .36, .32, .2)], eye={**_SIDE_EYE, "at": (.80, 1.55), "size": .85, "colour": (.72, .54, .24), "iris": 62, "pupil": 24},
    nose=dict(at=(0, .44, .54), pad=(.14, .10), colour=(.52, .38, .34), wet=.08, holes=(.15, .45), hole=(.085, .035), hole_tilt=42, split=.7),
    mouth=dict(half=.40, y=-.02, smile=.05, lip=.04, colour=(.40, .29, .26)),
    skin=dict(colour=(.80, .74, .64), cover="fur", hair=.07, paint=[("blob", (.66, .56, .45), (0, 1.0, .0), (.5, 1.0, 1.), .5)]),
    inside=dict(teeth="cud", rows=(.07, .13)),
    parts=[mane((1.35, 1.0, 2.2), (.60, .52, .42), (.86, .81, .71), centre=(0, 1.1), z=-1.7, wave=.10), ear((1.0, 1.60, -1.35), .70, .36, (.68, .58, .47), (.66, .48, .42), tip=.3, lean=104, turn=16, tuft=.2),
           horn([(.40, 2.45, -1.0), (1.00, 2.75, -1.35), (1.60, 2.20, -1.45), (1.55, 1.35, -1.0), (1.20, 1.05, -.35), (1.45, 1.25, .15)], [.32, .30, .26, .20, .13, .03], (.56, .46, .34), (.30, .24, .18), rings=17, size=(72, 190))])

SET["sheep"] = dict(
    name="Sheep", group="hoofed", solid=hoofed(.90, .60, .40, .36, .0, .46, .76), eye={**_SIDE_EYE, "at": (.78, 1.50), "size": .88, "colour": (.62, .46, .22), "iris": 64, "pupil": 25},
    nose=dict(at=(0, .42, .48), pad=(.13, .09), colour=(.16, .12, .12), wet=.12, holes=(.14, .43), hole=(.08, .032), hole_tilt=42, split=.7),
    mouth=dict(half=.38, y=-.02, smile=.06, lip=.04, colour=(.10, .08, .08)),
    skin=dict(colour=(.135, .11, .105), cover="fur", hair=.05, amount=.6, paint=[("blob", (.86, .82, .74), (0, 2.65, -1.2), (.95, .55, 1.2), .2)]),
    inside=dict(teeth="cud", rows=(.07, .13)),
    parts=[mane((1.75, 1.75, 2.2), (.66, .61, .53), (.92, .89, .82), centre=(0, 1.35), z=-1.45, wave=.05), ear((.98, 1.75, -1.1), .90, .42, (.12, .10, .095), (.34, .22, .21), tip=.25, lean=100, turn=18, tuft=0.)])

SET["deer"] = dict(
    name="Deer (stag)", group="hoofed", solid=hoofed(.88, .76, .33, .33, .0, .40, .74), eye={**_SIDE_EYE, "at": (.74, 1.60), "size": 1.05, "shape": "round"}, over=[("ball", (0, .42, .60), (.19, .13, .12), .08)],
    nose=dict(at=(0, .42, .68), pad=(.21, .14), colour=(.06, .05, .05), wet=.32, taper=.2, holes=(.13, .41), hole=(.06, .045), hole_tilt=25),
    mouth=dict(half=.36, y=-.02, smile=.06, lip=.04, colour=(.10, .07, .07)),
    skin=dict(colour=(.55, .36, .21), cover="fur", hair=.10, paint=[("blob", (.90, .85, .76), (0, -.2, .4), (.40, .24, .8), .25), ("blob", (.84, .76, .64), (.72, 1.60, -.5), (.34, .32, .5), .3),
        ("blob", (.34, .20, .12), (0, 1.2, .0), (.20, 1.0, .9), .5), ("blob", (.20, .13, .09), (0, .36, .5), (.33, .30, .3), .4)]),
    inside=dict(teeth="cud", rows=(.07, .13)),
    parts=[ear((.80, 2.2, -1.3), 1.25, .62, (.46, .30, .18), (.84, .74, .62), tip=.6, lean=62, turn=12, tuft=.7, tuft_colour=(.90, .84, .74)),
           horn([(.34, 2.70, -1.25), (.75, 3.20, -1.5), (1.25, 3.75, -1.45), (1.20, 4.45, -1.2)], [.12, .11, .09, .035], (.42, .30, .20), (.80, .72, .58), size=(40, 120)),
           horn([(.46, 2.85, -1.32), (.56, 3.15, -.85), (.60, 3.55, -.60)], [.085, .07, .03], (.44, .32, .21), (.80, .72, .58), size=(32, 80), hang="last"),
           horn([(1.08, 3.55, -1.47), (1.62, 3.85, -1.3), (1.80, 4.25, -1.1)], [.085, .07, .03], (.44, .32, .21), (.80, .72, .58), size=(32, 80), hang="last")])

SET["camel"] = dict(
    name="Camel", group="hoofed", solid=hoofed(.92, .85, .52, .44, .0, .48, .80), eye={**_SIDE_EYE, "at": (.84, 1.66), "shape": "round", "heavy": 2, "open": (1.1, .9)},
    over=[("ball", (.22, .22, .58), (.27, .28, .24), .09)],
    nose=dict(at=(0, .56, .74), holes=(.22, .60), hole=(.13, .03), hole_tilt=42, split=1.3),
    mouth=dict(half=.52, y=-.08, smile=.10, lip=.05, colour=(.34, .24, .20)),
    skin=dict(colour=(.73, .56, .36), cover="fur", hair=.13, paint=[("blob", (.82, .70, .53), (0, .2, .6), (.6, .5, .6), .5), ("blob", (.50, .35, .21), (0, 2.7, -1.1), (.7, .5, 1.), .4)]),
    inside=dict(teeth="grass", rows=(.09, .14), ivory=(.78, .68, .46)),
    parts=[ear((.80, 2.35, -1.4), .48, .36, (.62, .46, .29), (.52, .37, .28), tip=.2, lean=34, tuft=.5), mane((.75, .95, .5), (.44, .30, .18), (.64, .47, .30), centre=(0, 2.1), z=-1.35, wave=.14)])

SET["giraffe"] = dict(
    name="Giraffe", group="hoofed", solid=hoofed(.90, .92, .40, .38, .0, .42, .78), eye={**_SIDE_EYE, "at": (.84, 1.72), "shape": "round", "size": 1.1},
    nose=dict(at=(0, .46, .80), holes=(.19, .48), hole=(.11, .035), hole_tilt=45),
    mouth=dict(half=.44, y=-.05, smile=.07, lip=.045, colour=(.34, .25, .24)),
    skin=dict(colour=(.88, .76, .54), cover="fur", hair=.05, amount=.6, paint=[("spots", (.54, .29, .12), .34, .60, (.95, 1.1, -1.0), (.75, 1.5, 1.0), None),
        ("blob", (.66, .52, .40), (0, .25, .7), (.5, .5, .6), .5), ("spots", (.58, .34, .16), .22, .42, (0, 2.1, -.6), (.6, .6, .9), None)]),
    inside=dict(teeth="cud", rows=(.07, .13), tongue=(.28, .20, .27)),
    parts=[ear((.90, 2.15, -1.35), .95, .46, (.80, .66, .44), (.86, .76, .62), tip=.5, lean=76, turn=12, tuft=.6, tuft_colour=(.92, .85, .72)),
           horn([(.36, 2.65, -1.15), (.42, 3.15, -1.2), (.45, 3.35, -1.2), (.45, 3.47, -1.2)], [.13, .11, .16, .05], (.72, .54, .33), (.12, .08, .06), wet=.02)])

SET["pig"] = dict(
    name="Pig", group="hoofed", solid=[("ball", (0, 1.30, -1.45), (1.18, 1.20, 1.25), .1), NECK, ("ball", (.62, .30, -1.0), (.72, .80, .72), .4),
        ("bone", (0, .72, -.60), (0, .48, .48), .62, .37, .3, (1.05, 1)), ("bone", (0, -.05, -.9), (0, -.12, .18), .50, .30, .2, (1.25, 1)), ("bone", (0, .46, .44), (0, .46, .60), .41, .40, .06, (1.1, 1))],
    eye=dict(at=(.66, 1.25), size=.66, yaw=24, open=(1.1, .95), tilt=6, colour=(.34, .24, .16), iris=54, pupil=22, liner=.05, lid=(.60, .36, .33)),
    nose=dict(at=(0, .48, .95), pad=(.42, .35), colour=(.86, .53, .49), wet=.14, taper=-.1, holes=(.165, .47), hole=(.085, .12), hole_tilt=8),
    mouth=dict(half=.56, smile=.15, lip=.045, colour=(.66, .36, .34), y=-.02),
    skin=dict(colour=(.90, .64, .57), cover="skin", amount=.7, paint=[("blob", (.94, .74, .66), (0, 2.1, -.7), (.7, .7, .9), .6), ("blob", (.84, .52, .47), (.9, .35, -.7), (.4, .5, .6), .7)]),
    inside=dict(teeth="human", rows=(.10, .10), ivory=(.84, .76, .58)),
    parts=[ear((.78, 2.05, -1.0), 1.15, 1.0, (.88, .61, .54), (.84, .50, .46), tip=.9, round_=.7, lean=28, turn=14, fold=75, tuft=0., fur=.2)])

SET["wild_boar"] = dict(
    name="Wild boar", group="hoofed", solid=[("ball", (0, 1.45, -1.50), (1.02, 1.15, 1.25), .1), NECK, ("ball", (.52, .30, -1.1), (.62, .80, .70), .4),
        ("bone", (0, .95, -.60), (0, .45, .72), .56, .31, .3, (1.0, 1)), ("bone", (0, -.05, -.9), (0, -.12, .42), .48, .26, .2, (1.3, 1)), ("bone", (0, .42, .72), (0, .42, .86), .33, .32, .06, (1.1, 1))],
    eye=dict(at=(.58, 1.42), size=.58, yaw=26, open=(1.1, .95), tilt=10, colour=(.40, .20, .08), iris=62, pupil=24, liner=.07),
    nose=dict(at=(0, .44, 1.14), pad=(.34, .28), colour=(.20, .15, .15), wet=.25, taper=-.1, holes=(.135, .43), hole=(.07, .09), hole_tilt=8),
    mouth=dict(half=.52, smile=.13, lip=.05, colour=(.10, .075, .07), y=-.02),
    skin=dict(colour=(.25, .19, .145), cover="fur", hair=.34, amount=1.2, paint=[("blob", (.46, .38, .29), (.62, .5, -.3), (.5, .5, .9), .5)]),
    inside=dict(teeth="human", rows=(.10, .10), ivory=(.76, .66, .46)),
    parts=[mane((1.15, 1.75, 1.3), (.20, .15, .11), (.44, .35, .26), centre=(0, 1.1), z=-1.6, wave=.16), ear((.72, 2.15, -1.2), .85, .62, (.22, .17, .13), (.30, .22, .18), tip=.8, round_=.7, lean=26, tuft=.6, tuft_colour=(.34, .27, .20)),
           tusk("l3", [(.02, -.10, .02), (.16, .18, .12), (.20, .50, .04)], [.085, .07, .015])])

SET["elephant"] = dict(
    name="Elephant", group="hoofed", solid=[("ball", (0, 1.70, -1.45), (1.12, 1.25, 1.25), .1), NECK, ("ball", (.45, 2.35, -1.1), (.55, .50, .6), .3), ("ball", (.55, .55, -1.0), (.60, .85, .65), .4),
        ("bone", (0, 1.60, -.35), (0, .72, .10), .50, .40, .3), ("ball", (0, .05, -.45), (.52, .36, .55), .2)],
    eye=dict(at=(.78, 1.35), size=.58, yaw=34, open=(1.1, 1.), tilt=-6, colour=(.44, .27, .12), iris=58, pupil=22, liner=.06, lid=(.16, .14, .14), heavy=2),
    nose=dict(at=(0, .9, .4), holes=(.3, .8), hole=(0, 0)),
    mouth=dict(half=.46, smile=.13, lip=.045, colour=(.52, .36, .34)),
    skin=dict(colour=(.40, .375, .365), cover="leather", amount=1.3, paint=[("blob", (.56, .44, .41), (0, .0, .1), (.5, .3, .5), .5)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.76, .46, .44), flesh=(.62, .32, .30)),
    parts=[ear((.45, 1.75, -1.70), 2.5, 2.4, (.37, .345, .335), (.44, .385, .37), tip=0., lean=88, turn=-14, tuft=0., fur=.3, cup=.10, size=(140, 130)),
           horn([(0, 1.00, .05), (0, .74, .62), (.01, .98, 1.18), (.04, 1.62, 1.40), (.10, 2.30, 1.22), (.16, 2.72, .92)], [.42, .37, .30, .24, .19, .15], (.40, .375, .365), (.42, .39, .38), rings=26, both=False, size=(96, 200), wet=.03),
           horn([(.46, .48, -.10), (.58, .18, .45), (.72, .20, 1.0), (.80, .42, 1.35)], [.17, .15, .11, .03], (.90, .85, .74), (.90, .86, .76), wet=.2)])

SET["rhino"] = dict(
    name="Rhinoceros", group="hoofed", solid=hoofed(1.05, .62, .60, .46, .0, .58, .84), eye={**_SIDE_EYE, "at": (.88, 1.45), "size": .62, "shape": "round", "heavy": 2},
    nose=dict(at=(0, .55, .6), holes=(.34, .44), hole=(.10, .065), hole_tilt=35),
    mouth=dict(half=.54, y=-.06, smile=.05, bow=.05, lip=.05, colour=(.34, .28, .27)),
    skin=dict(colour=(.45, .42, .40), cover="leather", amount=1.6),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.72, .44, .42), flesh=(.58, .32, .30)),
    parts=[ear((.72, 2.55, -1.35), .75, .50, (.42, .39, .37), (.50, .42, .39), tip=.3, lean=22, tuft=.3),
           horn([(0, .78, .42), (0, 1.15, 1.00), (0, 1.85, 1.25)], [.30, .21, .03], (.40, .36, .32), (.18, .16, .15), both=False), horn([(0, 1.38, .05), (0, 1.65, .42), (0, 1.98, .55)], [.22, .15, .03], (.40, .36, .32), (.20, .18, .16), both=False, size=(48, 80))])

SET["hippo"] = dict(
    name="Hippopotamus", group="hoofed", solid=[("ball", (0, 1.50, -1.45), (.95, .90, 1.15), .1), NECK, ("bone", (0, 1.15, -.8), (0, .35, .25), .55, .50, .35, (1.3, 1)), ("ball", (.45, .26, .22), (.48, .46, .46), .2),
        ("bone", (0, -.10, -1.0), (0, -.20, .15), .50, .34, .25, (2.0, 1)), ("ball", (.30, .68, .42), (.20, .15, .16), .12)],
    eye=dict(at=(.70, 1.95), size=.66, yaw=26, open=(1.05, 1.05), tilt=0, colour=(.42, .24, .12), iris=56, pupil=22, liner=.05, lid=(.40, .24, .23), bulge=.9, heavy=3),
    nose=dict(at=(0, .7, .6), holes=(.30, .72), hole=(.075, .045), hole_tilt=25),
    mouth=dict(half=.82, smile=.10, power=3, lip=.05, colour=(.46, .29, .28)),
    skin=dict(colour=(.46, .36, .36), cover="leather", wet=.14, amount=.9, paint=[("blob", (.72, .50, .46), (.55, .05, .2), (.55, .34, .7), .5), ("blob", (.70, .48, .44), (.70, 1.95, -.6), (.36, .30, .5), .5)]),
    inside=dict(teeth="carnivore", rows=(.10, .15), ivory=(.84, .76, .54), tongue=(.80, .50, .47), flesh=(.72, .40, .37)),
    parts=[ear((.82, 2.20, -1.4), .42, .36, (.44, .34, .34), (.66, .44, .41), tip=.05, lean=34, tuft=0.)])

# ── rabbits and rodents ─────────────────────────────────────────────────────────────────────────────────────────────
def _small(skull=1.1, long=.35, wide=.30, high=.30, cheek=1.1) -> List:
    return [("ball", (0, 1.15, -1.4), (skull, 1.20, 1.30), .1), NECK, ("ball", (.55, .45, -1.0), (.62 * cheek, .72, .72), .45),
            ("bone", (0, .85, -.55), (0, .38, long - .20), .55, high * .8, .4), ("ball", (wide * .55, .14, long - .24), (wide * .75, .24, .30), .12), ("ball", (0, -.17, long - .42), (.20, .16, .26), .14)]


_BEAD = dict(at=(.72, 1.18), size=1.0, yaw=42, open=(1., 1.35), tilt=0, colour=(.05, .035, .03), iris=86, pupil=40, liner=.05, bulge=.75, gloss=1.2)

SET["rabbit"] = dict(
    name="Rabbit", group="rodents", solid=_small(1.02, .34, .32, .32, 1.1), eye={**_BEAD, "colour": (.22, .11, .05), "pupil": 42},
    nose=dict(at=(0, .44, .34), pad=(.11, .06), colour=(.80, .52, .49), wet=.08, taper=.7, holes=(.06, .43), hole=(.05, .014), hole_tilt=32, split=1.1),
    mouth=dict(half=.33, smile=-.05, power=1.3, lip=.03, colour=(.50, .31, .29)),
    skin=dict(colour=(.58, .47, .36), cover="fur", hair=.16, paint=[("blob", (.90, .86, .79), (.24, .10, .2), (.34, .26, .5), .4), ("blob", (.86, .80, .70), (.72, 1.18, -.5), (.40, .42, .6), .3), ("blob", (.88, .84, .77), (0, -.4, -.2), (.7, .4, .9), .4)]),
    inside=dict(teeth="rodent", rows=(.26, .20), tongue_width=.4),
    parts=[ear((.42, 2.05, -1.25), 2.35, .68, (.55, .44, .33), (.84, .62, .56), tip=.35, lean=9, turn=4, tuft=.3, tuft_colour=(.72, .62, .50), size=(90, 170))])

SET["mouse"] = dict(
    name="Mouse", group="rodents", solid=_small(1.0, .55, .24, .24, .95), eye={**_BEAD, "at": (.60, 1.10), "size": .92},
    nose=dict(at=(0, .36, .56), pad=(.095, .07), colour=(.86, .56, .53), wet=.16, taper=.3, holes=(.05, .35), hole=(.025, .018), split=.8),
    mouth=dict(half=.28, smile=-.03, lip=.028, colour=(.60, .38, .36)),
    skin=dict(colour=(.53, .47, .42), cover="fur", hair=.12, paint=[("blob", (.90, .86, .81), (0, -.05, .2), (.55, .30, .9), .4), ("blob", (.80, .60, .55), (0, .30, .5), (.2, .2, .25), .5)]),
    inside=dict(teeth="rodent", rows=(.24, .26), tongue_width=.4, ivory=(.88, .78, .48)),
    parts=[ear((.80, 1.85, -1.2), 1.35, 1.45, (.58, .46, .42), (.84, .60, .56), tip=0., lean=38, turn=6, tuft=.1, fur=.3, cup=.2)])

SET["rat"] = dict(
    name="Rat", group="rodents", solid=_small(.95, .78, .27, .28, .9), eye={**_BEAD, "at": (.56, 1.15), "size": .68},
    nose=dict(at=(0, .38, .80), pad=(.11, .08), colour=(.76, .46, .44), wet=.16, taper=.3, holes=(.06, .37), hole=(.03, .02), split=.8),
    mouth=dict(half=.31, smile=-.03, lip=.03, colour=(.52, .32, .30)),
    skin=dict(colour=(.33, .28, .24), cover="fur", hair=.20, amount=1.2, paint=[("blob", (.56, .50, .44), (0, -.1, .2), (.55, .32, 1.1), .4)]),
    inside=dict(teeth="rodent", rows=(.26, .32), tongue_width=.4, ivory=(.84, .62, .24)),
    parts=[ear((.78, 1.85, -1.3), .80, .85, (.52, .38, .35), (.70, .48, .45), tip=0., lean=42, turn=6, tuft=.1, fur=.3)])

SET["squirrel"] = dict(
    name="Squirrel", group="rodents", solid=_small(1.0, .42, .26, .26, 1.05), eye={**_BEAD, "at": (.64, 1.20), "size": 1.05},
    nose=dict(at=(0, .38, .42), pad=(.095, .065), colour=(.30, .19, .17), wet=.12, taper=.3, holes=(.05, .37), hole=(.026, .018), split=.9),
    mouth=dict(half=.30, smile=-.04, lip=.028, colour=(.34, .20, .18)),
    skin=dict(colour=(.66, .33, .14), cover="fur", hair=.16, paint=[("blob", (.94, .90, .83), (0, -.10, .1), (.55, .34, .9), .3), ("blob", (.90, .78, .62), (.64, 1.20, -.4), (.36, .38, .6), .25)]),
    inside=dict(teeth="rodent", rows=(.25, .27), tongue_width=.4, ivory=(.86, .64, .28)),
    parts=[ear((.66, 1.95, -1.2), .85, .55, (.56, .26, .11), (.78, .56, .44), tip=.8, round_=.7, lean=14, turn=8, tuft=.7, tuft_colour=(.72, .40, .20)), ])

# ── reptiles, frog, fish ────────────────────────────────────────────────────────────────────────────────────────────
SET["crocodile"] = dict(
    name="Crocodile", group="reptiles", quality="medium", solid=[("ball", (0, .95, -1.45), (1.12, .72, 1.15), .1), NECK, ("bone", (0, .60, -.9), (0, .22, .78), .56, .30, .3, (1.55, .9)), ("ball", (.20, .36, .86), (.24, .16, .20), .12),
        ("bone", (0, -.12, -1.1), (0, -.14, .72), .46, .20, .2, (2.0, 1)), ("ball", (.62, .28, -.10), (.22, .18, .34), .2)],
    eye=dict(at=(.58, 1.42), size=.84, yaw=22, open=(1.1, 1.), tilt=10, colour=(.72, .66, .20), iris=70, pupil=20, shape="slit", liner=.05, bulge=.9, heavy=3, lid=(.10, .11, .06)),
    nose=dict(at=(0, .5, 1.0), holes=(.13, .47), hole=(.065, .032), hole_tilt=35),
    mouth=dict(half=.78, smile=.10, power=3, lip=.035, colour=(.22, .22, .14)),
    skin=dict(colour=(.33, .36, .20), cover="plates", size=.17, paint=[("blob", (.74, .71, .50), (0, -.42, .0), (1.1, .40, 1.4), .25), ("blob", (.17, .19, .11), (0, 1.5, -.9), (1., .5, 1.2), .6), ("blob", (.20, .22, .12), (0, .6, .3), (.25, .4, .9), .5)]),
    inside=dict(teeth="peg", rows=(.13, .12), tongue=(.72, .52, .40), flesh=(.78, .58, .44), gum=(.70, .50, .38), dark=(.14, .08, .06)),
    parts=[tusk("u5", [(0, .05, .03), (.01, -.13, .05)], [.045, .03, .006]), tusk("u2", [(0, .05, .03), (.02, -.15, .05)], [.05, .035, .006]), tusk("l7", [(0, -.05, .05), (0, .15, .07)], [.045, .03, .006])])

SET["lizard"] = dict(
    name="Lizard", group="reptiles", solid=[("ball", (0, .95, -1.4), (1.05, .92, 1.15), .1), NECK, ("bone", (0, .70, -.7), (0, .25, .28), .62, .32, .35, (1.15, 1)), ("bone", (0, -.10, -1.0), (0, -.14, .18), .52, .25, .2, (1.5, 1)), ("ball", (.72, .15, -.8), (.50, .48, .6), .3)],
    eye=dict(at=(.72, 1.12), size=.95, yaw=40, open=(1., 1.25), tilt=0, colour=(.88, .56, .12), iris=68, pupil=20, liner=.07, bulge=.85, heavy=2, lid=(.16, .26, .08)),
    nose=dict(at=(0, .45, .5), holes=(.13, .42), hole=(.03, .026)),
    mouth=dict(half=.72, smile=.14, power=2.5, lip=.025, colour=(.24, .32, .12)),
    skin=dict(colour=(.35, .62, .18), cover="scales", size=.10, wet=.05, paint=[("blob", (.78, .84, .48), (0, -.35, .0), (1.0, .40, 1.2), .3), ("blob", (.16, .44, .36), (0, 1.5, -.8), (.9, .6, 1.2), .6), ("line", (.12, .22, .08), [(.80, 1.0, -.5), (1.05, .7, -1.0)], .07)]),
    inside=dict(teeth="needle", rows=(.05, .05), tongue=(.82, .44, .46), flesh=(.74, .46, .44)),
    parts=[horn([(0, y, z), (0, y + .20, z - .02), (0, y + .36 * k, z - .16)], [.085, .06, .01], (.34, .54, .20), (.66, .68, .30), both=False, size=(24, 48)) for y, z, k in ((1.62, -.62, .8), (1.78, -.90, 1.), (1.86, -1.20, 1.15), (1.86, -1.50, 1.2))])

SET["snake"] = dict(
    name="Snake (viper)", group="reptiles", solid=[("ball", (0, .78, -1.35), (1.15, .66, 1.05), .1), ("bone", (0, -.2, -2.0), (0, -3.2, -2.5), .75, .95, .5), ("bone", (0, .55, -.7), (0, .24, .22), .56, .32, .35, (1.35, 1)),
        ("bone", (0, -.06, -1.1), (0, -.10, .12), .42, .22, .2, (1.9, 1)), ("bone", (.50, 1.12, -.35), (.95, 1.10, -.95), .13, .12, .16)],
    eye=dict(at=(.68, .92), size=.78, yaw=36, open=(1.1, 1.), tilt=16, colour=(.90, .62, .10), iris=76, pupil=24, shape="slit", liner=.05, bulge=.7, lid=(.10, .08, .05)),
    nose=dict(at=(0, .4, .5), holes=(.17, .38), hole=(.035, .03)),
    mouth=dict(half=.74, smile=.15, power=2.6, lip=.022, colour=(.26, .20, .12)),
    skin=dict(colour=(.56, .44, .24), cover="scales", size=.125, stretch=(1.2, .85, .9), wet=.08, paint=[("blob", (.86, .78, .58), (0, -.22, .0), (1.1, .30, 1.3), .3),
        ("blob", (.24, .16, .09), (0, 1.3, -.9), (.34, .5, 1.1), .25), ("line", (.20, .13, .07), [(.55, .88, -.2), (.95, .62, -.8), (1.15, .30, -1.3)], .12)]),
    inside=dict(teeth="snake", rows=(.22, .05), tongue=None, flesh=(.84, .58, .56), dark=(.20, .08, .08), gum=(.84, .60, .58)),
    parts=[])

SET["turtle"] = dict(
    name="Turtle", group="reptiles", solid=[("ball", (0, .95, -1.4), (1.0, .90, 1.15), .1), ("bone", (0, -.2, -2.0), (0, -3.2, -2.5), .80, .95, .5), ("bone", (0, .70, -.7), (0, .32, .12), .60, .34, .35, (1.05, 1)), ("bone", (0, -.10, -1.0), (0, -.16, .0), .50, .26, .2, (1.35, 1))],
    eye=dict(at=(.66, 1.08), size=.90, yaw=36, open=(1., 1.05), tilt=-10, colour=(.46, .36, .14), iris=66, pupil=26, liner=.05, bulge=.8, heavy=3, lid=(.20, .22, .12)),
    nose=dict(at=(0, .5, .4), holes=(.075, .50), hole=(.03, .03)),
    mouth=dict(half=.58, smile=.02, bow=.11, bow_width=.28, lip=.05, colour=(.42, .38, .22), hard=True, reach=.8, up=.2),
    skin=dict(colour=(.44, .45, .26), cover="plates", size=.19, paint=[("blob", (.66, .60, .38), (0, .12, .3), (.60, .28, .7), .25), ("blob", (.72, .68, .46), (0, -.5, -.2), (.9, .4, 1.), .4)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.80, .50, .46), flesh=(.72, .44, .40)))

SET["frog"] = dict(
    name="Frog", group="reptiles", solid=[("ball", (0, .70, -1.2), (1.32, .74, 1.05), .1), NECK, ("ball", (0, .22, -.55), (1.05, .40, .62), .3), ("ball", (0, -.28, -.85), (1.12, .42, .80), .25), ("ball", (.66, 1.18, -.70), (.44, .42, .44), .15)],
    eye=dict(at=(.72, 1.34), size=1.30, yaw=26, open=(1.05, 1.15), tilt=0, colour=(.88, .66, .16), iris=66, pupil=22, shape="bar", liner=.05, bulge=1.2, lid=(.16, .26, .08)),
    nose=dict(at=(0, .55, .2), holes=(.13, .58), hole=(.03, .022)),
    mouth=dict(half=1.0, smile=.16, power=2.4, lip=.028, colour=(.26, .36, .12), reach=.55),
    skin=dict(colour=(.36, .60, .16), cover="skin", amount=.5, wet=.38, paint=[("blob", (.90, .88, .66), (0, -.48, -.2), (1.5, .42, 1.3), .2), ("spots", (.15, .27, .07), .36, .36, (.6, 1.1, -.9), (1.1, .7, 1.2), None)]),
    inside=dict(teeth="none", rows=(.04, .04), tongue=(.84, .48, .47), flesh=(.80, .50, .47), tongue_width=.7, gape=.45))

SET["fish"] = dict(
    name="Fish", group="reptiles", solid=[("ball", (0, .75, -1.35), (.92, 1.45, 1.35), .1), ("bone", (0, .2, -2.0), (0, -3.0, -2.6), .85, .9, .6), ("bone", (0, .35, -.6), (0, .10, .05), .62, .36, .4, (1., 1.1))],
    eye=dict(at=(.72, 1.05), size=1.25, yaw=50, open=(1.25, 1.75), tilt=0, colour=(.90, .74, .30), iris=62, pupil=34, liner=.035, bulge=.7, lid=(.22, .24, .26), shade=.3),
    nose=dict(at=(0, .7, .1), holes=(.19, .72), hole=(.025, .02)),
    mouth=dict(half=.44, smile=-.14, power=1.8, lip=.10, colour=(.76, .46, .36), flesh=.13),
    skin=dict(colour=(.58, .62, .66), cover="scales", size=.17, wet=.30, paint=[("blob", (.90, .88, .84), (0, -.5, -.2), (.9, .7, 1.2), .5), ("blob", (.26, .34, .44), (0, 2.1, -1.1), (.7, .8, 1.3), .6), ("blob", (.88, .48, .22), (.85, .2, -.9), (.3, .8, .5), .5)]),
    inside=dict(teeth="none", rows=(.04, .04), tongue=(.78, .52, .50), flesh=(.78, .48, .46)),
    parts=[dict(type="fin", at=(0, 1.9, -1.5), height=1.15, width=1.0, cup=-.2, tip=.6, look=dict(colour=(.36, .44, .54), tip=(.84, .48, .24), rays=9), both=False), dict(type="fin", at=(.80, .35, -1.3), height=1.25, width=1.1, lean=96, turn=-12, cup=.1, tip=.3, look=dict(colour=(.66, .46, .34), tip=(.90, .54, .28), rays=8))])

SET["shark"] = dict(
    name="Shark", group="reptiles", solid=[("ball", (0, .95, -1.35), (1.22, 1.10, 1.25), .1), ("bone", (0, .2, -2.0), (0, -3.0, -2.6), 1.05, 1.15, .6), ("bone", (0, .80, -.5), (0, .92, .78), .70, .18, .4, (1.25, 1)), ("ball", (0, .02, -.45), (.84, .36, .52), .2)],
    eye=dict(at=(.90, 1.05), size=.72, yaw=52, open=(1.15, 1.5), tilt=0, colour=(.04, .04, .045), iris=88, pupil=50, liner=.03, bulge=.6, gloss=1.1),
    nose=dict(at=(0, .7, .7), holes=(.27, .66), hole=(.09, .025), hole_tilt=-25),
    mouth=dict(half=.80, smile=-.26, power=1.8, lip=.05, colour=(.70, .46, .45), reach=.5),
    skin=dict(colour=(.42, .47, .52), cover="skin", amount=.35, wet=.20, vary=.07, paint=[("blob", (.90, .90, .89), (0, -.25, .2), (1.35, .78, 1.5), .10), ("line", (.25, .28, .31), [(1.10, .55, -1.0), (1.15, -.15, -1.1)], .03, .04), ("line", (.25, .28, .31), [(1.00, .55, -.8), (1.05, -.12, -.9)], .03, .04)]),
    inside=dict(teeth="shark", rows=(.13, .12), tongue=None, flesh=(.74, .36, .36), dark=(.16, .05, .05), gum=(.80, .48, .48), ivory=(.93, .91, .86)),
    parts=[dict(type="fin", at=(0, 1.75, -1.9), height=1.5, width=1.15, cup=-.1, tip=.8, look=dict(colour=(.38, .43, .48), tip=(.30, .34, .39), rays=1), both=False)])

# ── birds ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _bird(skull=1.0, high=1.05, cheek=.7) -> List:
    return [("ball", (0, 1.15, -1.35), (skull, high, 1.15), .1), ("bone", (0, .1, -1.9), (0, -3.2, -2.5), .72, 1.0, .6), ("ball", (.40, .50, -1.0), (cheek, .70, .70), .4)]


def _beak(half=.30, long=.9, high=.34, hook=.25, y=.0) -> List:
    """Upper and lower beak; the edge between them is the mouth."""
    return [("bone", (0, y + high * .75, -.45), (0, y + high * .35, long * .55 - .1), high, high * .72, .12, (half / high * 1.15, 1)), ("ball", (0, y + .02 - hook * .4, long * .62), (half * .50, high * .42 + hook * .5, .24), .16),
            ("bone", (0, y - .05, -.5), (0, y - .10, long * .42 - .1), .24, .16, .08, (half / .24 * .95, 1))]


_BILL = dict(hard=True, reach=1.0, up=.15)

SET["parrot"] = dict(
    name="Parrot (macaw)", group="birds", quality="medium", solid=_bird(1.02, 1.05, .72) + _beak(.40, .95, .52, .42, .0),
    eye=dict(at=(.66, 1.25), size=.70, yaw=42, open=(1., 1.35), tilt=0, colour=(.92, .84, .46), iris=62, pupil=26, liner=.04, bulge=.6, lid=(.12, .10, .09)),
    nose=dict(at=(0, .75, .3), holes=(.13, .86), hole=(.035, .03)),
    mouth=dict(half=.46, y=.02, smile=.12, bow=.20, bow_width=.5, lip=.035, colour=(.08, .07, .07), **_BILL),
    skin=dict(colour=(.80, .09, .07), cover="feathers", size=.15, hair=.12, paint=[("bald", (.78, .95, -.5), (.42, .46, .6), .15), ("blob", (.94, .90, .84), (.78, .95, -.5), (.42, .46, .6), .12),
        ("bald", (0, .34, .4), (.56, .74, .78), .08), ("blob", (.92, .87, .76), (0, .42, .4), (.54, .62, .78), .08), ("blob", (.09, .08, .08), (0, -.28, .3), (.56, .34, .80), .10), ("line", (.70, .12, .10), [(.58, .95, -.3), (.95, .90, -.8)], .018), ("line", (.70, .12, .10), [(.58, .78, -.3), (.95, .74, -.8)], .018)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.24, .19, .19), flesh=(.34, .22, .22), tongue_width=.5))

SET["eagle"] = dict(
    name="Eagle", group="birds", quality="medium", solid=_bird(1.0, .92, .66) + _beak(.34, 1.05, .42, .36, .0) + [("bone", (.24, 1.48, -.32), (.80, 1.52, -.75), .12, .09, .14)],
    eye=dict(at=(.58, 1.22), size=.84, yaw=32, open=(1.05, 1.15), tilt=16, colour=(.95, .78, .20), iris=64, pupil=24, liner=.05, bulge=.55, lid=(.14, .10, .07)),
    nose=dict(at=(0, .7, .4), holes=(.15, .66), hole=(.05, .026), hole_tilt=30),
    mouth=dict(half=.48, y=.04, smile=.16, bow=.20, bow_width=.42, lip=.04, colour=(.86, .62, .12), **_BILL),
    skin=dict(colour=(.95, .93, .88), cover="feathers", size=.17, hair=.22, paint=[("bald", (0, .20, .4), (.56, .72, .85), .08), ("blob", (.94, .70, .16), (0, .20, .4), (.58, .74, .85), .10), ("blob", (.20, .13, .09), (0, -1.5, -1.6), (1.6, .7, 1.6), .2)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.82, .52, .46), flesh=(.72, .40, .36), tongue_width=.45), end=-1.9)

_CONE = [("bone", (0, .26, -.45), (0, .03, 1.02), .44, .06, .08, (.95, 1)), ("bone", (0, .0, -.5), (0, -.02, .80), .24, .05, .05, (1.5, 1))]

SET["crow"] = dict(
    name="Crow", group="birds", quality="medium", solid=_bird(.88, .90, .46) + _CONE,
    eye=dict(at=(.66, 1.18), size=.66, yaw=42, open=(1., 1.35), tilt=0, colour=(.10, .065, .05), iris=78, pupil=36, liner=.03, bulge=.7, gloss=1.2),
    nose=dict(at=(0, .6, .4), holes=(.13, .52), hole=(.04, .02)),
    mouth=dict(half=.46, y=.04, smile=.13, bow=.07, bow_width=.3, slope=1.25, flesh=.05, lip=.025, colour=(.05, .05, .055), **_BILL),
    skin=dict(colour=(.095, .095, .115), cover="feathers", size=.15, hair=.24, wet=.20, amount=.7, paint=[("bald", (0, .12, .5), (.46, .46, .80), .08), ("blob", (.15, .145, .15), (0, .12, .5), (.46, .46, .80), .10), ("blob", (.13, .16, .29), (.5, 1.6, -.9), (.6, .5, .8), .7)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.46, .24, .25), flesh=(.60, .26, .28), tongue_width=.4))

SET["owl"] = dict(
    name="Owl", group="birds", quality="medium", solid=[("ball", (0, 1.10, -1.25), (1.45, 1.35, 1.05), .1), ("bone", (0, -.1, -1.8), (0, -3.2, -2.3), 1.15, 1.3, .6), ("ball", (.60, 1.05, -.42), (.62, .66, .22), .25)] + _beak(.17, .42, .28, .30, .18),
    eye=dict(at=(.58, 1.20), size=1.55, yaw=6, open=(1.00, 1.72), tilt=0, colour=(.96, .62, .08), iris=62, pupil=30, liner=.06, bulge=.45, lid=(.10, .07, .05), shade=.4),
    nose=dict(at=(0, .7, .1), holes=(.07, .62), hole=(.02, .016)),
    mouth=dict(half=.30, y=.20, smile=.06, bow=.14, bow_width=.45, lip=.025, colour=(.20, .17, .13), **_BILL),
    skin=dict(colour=(.50, .37, .23), cover="feathers", size=.17, hair=.16, paint=[("blob", (.80, .68, .50), (.60, 1.08, -.2), (.62, .70, .6), .18), ("stripes", (.38, .26, .15), 5., .36, (.60, 1.08, -.2), (.62, .68, .6), "out"), ("blob", (.93, .88, .78), (0, 1.0, .0), (.16, .62, .6), .4),
        ("blob", (.14, .10, .07), (1.22, 1.05, -.5), (.14, .85, .5), .4), ("bald", (0, .40, .2), (.20, .36, .35), .1), ("blob", (.24, .21, .17), (0, .40, .2), (.20, .36, .35), .12), ("spots", (.20, .13, .08), .24, .32, (0, 2.1, -1.0), (1.3, .6, 1.2), None)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.78, .50, .47), flesh=(.66, .36, .34)),
    parts=[ear((.74, 2.05, -.95), .85, .50, (.40, .28, .17), (.24, .16, .10), tip=1., round_=.8, lean=26, tuft=.6, tuft_colour=(.60, .46, .30), fur=1.6)])

SET["duck"] = dict(
    name="Duck", group="birds", quality="medium", solid=_bird(.95, 1.05, .66) + [("bone", (0, .36, -.45), (0, .14, .62), .36, .16, .15, (1.35, 1)), ("ball", (0, .12, .66), (.44, .11, .32), .12), ("bone", (0, -.04, -.5), (0, -.04, .50), .22, .10, .08, (2.2, 1))],
    eye=dict(at=(.72, 1.22), size=.62, yaw=46, open=(1., 1.4), tilt=0, colour=(.16, .09, .05), iris=76, pupil=36, liner=.03, bulge=.7, gloss=1.2),
    nose=dict(at=(0, .5, .2), holes=(.14, .42), hole=(.05, .024), hole_tilt=20),
    mouth=dict(half=.50, y=.03, smile=.05, lip=.022, colour=(.62, .42, .08), flesh=.06, **_BILL),
    skin=dict(colour=(.07, .30, .17), cover="feathers", size=.11, hair=.10, wet=.22, paint=[("bald", (0, .12, .5), (.60, .40, .9), .06), ("blob", (.90, .70, .18), (0, .12, .5), (.60, .40, .9), .08), ("blob", (.10, .18, .34), (.6, 1.7, -.8), (.5, .5, .8), .7), ("blob", (.94, .93, .90), (0, -1.18, -1.2), (1.5, .14, 1.6), .25), ("blob", (.36, .20, .13), (0, -1.75, -1.2), (1.6, .45, 1.6), .2)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.84, .58, .46), flesh=(.80, .54, .40), tongue_width=.6), end=-1.9)

SET["rooster"] = dict(
    name="Rooster", group="birds", quality="medium", solid=_bird(.86, .98, .58) + _beak(.24, .80, .30, .16, .05),
    eye=dict(at=(.60, 1.15), size=.70, yaw=44, open=(1., 1.35), tilt=0, colour=(.92, .50, .10), iris=62, pupil=26, liner=.04, bulge=.6, lid=(.60, .10, .09)),
    nose=dict(at=(0, .55, .3), holes=(.10, .48), hole=(.035, .02)),
    mouth=dict(half=.36, y=.05, smile=.08, bow=.10, bow_width=.4, lip=.025, colour=(.62, .44, .14), **_BILL),
    skin=dict(colour=(.78, .38, .10), cover="feathers", size=.15, hair=.26, paint=[("bald", (.58, 1.0, -.5), (.46, .55, .6), .14), ("blob", (.80, .11, .10), (.50, 1.0, -.5), (.56, .58, .7), .14), ("bald", (0, .22, .4), (.32, .42, .7), .08), ("blob", (.86, .68, .30), (0, .22, .35), (.32, .42, .62), .10)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.82, .50, .44), flesh=(.70, .38, .34), tongue_width=.45),
    parts=[*[dict(type="fin", at=(0, y, z), height=h, width=.40, cup=-.2, tip=.5, back=b, look=dict(colour=(.74, .09, .08), tip=(.84, .15, .12), rays=1), both=False, size=(40, 80))
            for y, z, h, b in ((1.80, -.50, .55, -24), (1.95, -.80, .80, -8), (2.02, -1.10, .90, 6), (1.98, -1.42, .85, 20), (1.85, -1.75, .70, 34))],
           dict(type="fin", hang="l12", at=(.13, .0, -.34), height=.85, width=.42, lean=176, cup=.1, tip=.0, look=dict(colour=(.80, .10, .09), tip=(.86, .14, .12), rays=1))], end=-1.9)

# ── monsters ────────────────────────────────────────────────────────────────────────────────────────────────────────
SET["orc"] = dict(
    name="Orc", group="fantasy", quality="high", solid=man(1.15, .19, 1.05, .32, .46, .12) + [("ball", (0, -.25, -.20), (.66, .32, .44), .2)],
    over=[("ball", (0, .74, .06), (.15, .13, .18), .10), ("ball", (.20, .70, -.04), (.17, .12, .14), .09)],
    eye=dict(at=(.47, 1.20), size=.84, yaw=4, open=(1., .85), tilt=10, sunk=.10, colour=(.86, .48, .10), iris=40, pupil=14, white=(.72, .62, .42), lid=(.10, .11, .05), liner=.05),
    nose=dict(at=(0, .70, .2), holes=(.15, .62), hole=(.085, .05), hole_tilt=-10),
    mouth=dict(half=.62, smile=-.10, lip=.085, colour=(.24, .25, .14), flesh=.12),
    skin=dict(colour=(.35, .43, .20), cover="skin", amount=1.5, wet=.10, paint=[("blob", (.24, .29, .13), (.47, 1.20, -.1), (.36, .26, .5), .5), ("blob", (.47, .50, .26), (0, .3, .2), (.6, .5, .6), .7), ("line", (.52, .40, .28), [(.36, 1.80, -.2), (.60, 1.10, -.1), (.66, .52, -.1)], .03, -.03)]),
    inside=dict(teeth="carnivore", rows=(.10, .09), ivory=(.80, .70, .44), dirty=.5),
    parts=[ear((1.05, 1.15, -1.3), 1.15, .62, (.33, .40, .19), (.42, .38, .24), tip=.9, round_=.7, lean=72, turn=6, tuft=0., fur=.3), tusk("l6", [(0, -.09, .03), (.05, .16, .10), (.04, .40, .04)], [.095, .075, .012])])

SET["goblin"] = dict(
    name="Goblin", group="fantasy", quality="high", solid=man(1.18, .10, .62, .20, .44, .05) + [("bone", (0, -.55, -.25), (0, -.82, .02), .22, .10, .25)],
    over=[("bone", (0, 1.15, -.20), (0, .72, .48), .13, .17, .12), ("bone", (0, .72, .46), (0, .48, .68), .16, .09, .08), ("ball", (.16, .66, .16), (.13, .11, .15), .08)],
    eye=dict(at=(.48, 1.22), size=1.15, yaw=8, open=(1., 1.05), tilt=14, colour=(.92, .82, .14), iris=46, pupil=12, white=(.84, .78, .48), lid=(.10, .13, .04), liner=.045),
    nose=dict(at=(0, .6, .7), holes=(.13, .58), hole=(.06, .035)),
    mouth=dict(half=.72, smile=.20, power=2.2, lip=.055, colour=(.26, .27, .12)),
    skin=dict(colour=(.45, .55, .20), cover="skin", amount=1.3, wet=.12, paint=[("blob", (.66, .54, .28), (0, .62, .5), (.3, .34, .5), .6), ("blob", (.28, .34, .11), (.48, 1.22, -.1), (.40, .34, .5), .5), ("spots", (.28, .32, .12), .22, .22, (.7, 1.2, -.7), (.9, 1.4, 1.), None)]),
    inside=dict(teeth="needle", rows=(.10, .10), ivory=(.84, .74, .42), dirty=.5),
    parts=[ear((1.02, 1.20, -1.2), 2.0, .85, (.43, .51, .19), (.62, .50, .28), tip=1., round_=.9, lean=74, turn=10, tuft=0., fur=.3, size=(110, 160))])

SET["troll"] = dict(
    name="Troll", group="fantasy", quality="high", solid=man(1.10, .24, 1.15, .38, .56, .10) + [("ball", (0, -.50, -.35), (.86, .42, .55), .25)],
    over=[("bone", (0, 1.05, -.15), (0, .66, .30), .16, .27, .14), ("ball", (.24, .62, .12), (.19, .17, .20), .10)],
    eye=dict(at=(.44, 1.22), size=.62, yaw=4, open=(1., 1.), tilt=-8, sunk=.12, colour=(.64, .58, .26), iris=46, pupil=16, white=(.66, .58, .42), lid=(.14, .13, .11), liner=.06),
    nose=dict(at=(0, .62, .5), holes=(.17, .50), hole=(.09, .07), hole_tilt=-10),
    mouth=dict(half=.74, smile=-.06, lip=.08, colour=(.34, .28, .26), flesh=.13),
    skin=dict(colour=(.42, .43, .40), cover="rotten", second=(.34, .38, .26), amount=1.1, paint=[("blob", (.56, .46, .42), (0, .62, .3), (.4, .34, .5), .6)]),
    inside=dict(teeth="broken", rows=(.12, .12), ivory=(.72, .62, .38), dirty=.6),
    parts=[ear((1.05, 1.15, -1.3), .95, .78, (.40, .40, .37), (.46, .40, .36), tip=.3, lean=66, turn=6, tuft=.2), mane((1.55, 1.7, 1.9), (.15, .14, .11), (.30, .28, .21), centre=(0, .9), z=-2.0, wave=.22), tusk("l7", [(0, -.06, .03), (.02, .20, .09)], [.085, .06, .012])])

SET["demon"] = dict(
    name="Demon", group="fantasy", quality="high", solid=man(1.10, .17, .80, .28, .48, .03) + [("ball", (0, -.80, .0), (.16, .24, .18), .15)], over=[("bone", (0, 1.15, -.18), (0, .66, .16), .09, .13, .12), ("ball", (.13, .62, .02), (.12, .09, .13), .07)],
    eye=dict(at=(.48, 1.20), size=.90, yaw=6, open=(1., .88), tilt=20, sunk=.06, colour=(1., .72, .10), iris=52, pupil=15, shape="slit", glow=.55, white=(.20, .03, .02), lid=(.10, .02, .02), liner=.06),
    nose=dict(at=(0, .62, .3), holes=(.11, .57), hole=(.065, .04)),
    mouth=dict(half=.56, smile=.06, lip=.055, colour=(.14, .03, .035)),
    skin=dict(colour=(.56, .075, .055), cover="leather", amount=1.1, wet=.16, paint=[("blob", (.24, .03, .03), (.48, 1.20, -.1), (.38, .28, .5), .5), ("blob", (.22, .03, .03), (0, 2.5, -1.), (.95, .7, 1.1), .6), ("line", (.14, .02, .02), [(0, 2.3, -.3), (0, 1.55, -.1)], .03, .03, True), ("line", (.16, .02, .02), [(.66, .86, -.2), (.60, .20, -.2)], .045, .05)]),
    inside=dict(teeth="fangs", rows=(.17, .13), ivory=(.90, .84, .68), tongue=(.50, .08, .12), flesh=(.40, .06, .07), gum=(.34, .07, .08)),
    parts=[ear((1.02, 1.20, -1.3), 1.15, .55, (.48, .065, .05), (.30, .04, .04), tip=1., round_=.8, lean=52, turn=6, tuft=0., fur=.3),
           horn([(.52, 2.25, -.75), (.95, 2.80, -.70), (1.20, 3.45, -1.0), (1.02, 4.05, -1.35)], [.25, .21, .14, .03], (.20, .15, .14), (.06, .05, .05), rings=10, size=(64, 150))])

SET["vampire"] = dict(
    name="Vampire", group="fantasy", quality="high", solid=man(1.10, .10, .68, .22, .45, -.02), over=[("bone", (0, 1.10, -.16), (0, .66, .17), .085, .115, .12), ("ball", (.11, .61, .03), (.10, .08, .12), .07)],
    eye=dict(at=(.50, 1.18), size=1.0, yaw=4, open=(1., .95), tilt=8, sunk=.05, colour=(.80, .06, .05), iris=36, pupil=13, white=(.80, .68, .64), lid=(.16, .07, .08), liner=.055),
    nose=dict(at=(0, .62, .3), holes=(.085, .565), hole=(.05, .03)),
    mouth=dict(half=.42, smile=.0, lip=.07, colour=(.46, .10, .12), wet=.3),
    skin=dict(colour=(.82, .77, .74), cover="skin", amount=.55, wet=.07, vary=.05, paint=[("blob", (.46, .33, .37), (.50, 1.16, -.1), (.36, .26, .5), .6), ("blob", (.58, .50, .51), (.74, .45, -.3), (.24, .42, .5), .7), ("blob", (.05, .045, .05), (0, 2.75, -1.6), (1.35, .80, 1.95), .12), ("blob", (.05, .045, .05), (1.28, 1.7, -1.7), (.40, 1.1, .9), .15), ("blob", (.05, .045, .05), (0, 2.16, -.3), (.16, .34, .6), .2),
        ("line", (.10, .07, .07), [(.20, 1.46, .0), (.50, 1.60, -.1), (.80, 1.58, -.4)], .05)]),
    inside=dict(teeth="human", rows=(.17, .14)),
    parts=[ear((1.04, 1.05, -1.3), .82, .46, (.78, .71, .68), (.64, .50, .49), tip=.9, round_=.6, lean=26, turn=8, tuft=0., fur=.2), tusk("u10", [(0, .03, -.01), (0, -.24, .03)], [.042, .034, .004], (.95, .93, .88))])

SET["undead"] = dict(
    name="Undead", group="fantasy", quality="high", solid=man(1.10, .13, .70, .20, .42, -.04) + [("cut", (.72, .42, -.10), (.26, .42, .30), .2)], over=[("bone", (0, 1.08, -.18), (0, .74, .03), .08, .09, .12)],
    eye=dict(at=(.50, 1.18), size=.98, yaw=4, open=(1., 1.05), tilt=-4, sunk=.15, colour=(.66, .70, .66), iris=36, pupil=9, white=(.66, .60, .46), lid=(.13, .06, .06), liner=.08, inner=(.44, .48, .46)),
    nose=dict(at=(0, .62, .2), holes=(.085, .60), hole=(.07, .09), hole_tilt=-70),
    mouth=dict(half=.50, smile=-.04, lip=.045, colour=(.28, .12, .11)),
    skin=dict(colour=(.50, .51, .41), cover="rotten", second=(.40, .15, .12), amount=1.3, paint=[("blob", (.18, .12, .11), (.50, 1.18, -.2), (.38, .32, .5), .5), ("blob", (.27, .22, .18), (.72, .42, -.2), (.26, .45, .5), .5)]),
    inside=dict(teeth="broken", rows=(.17, .15), ivory=(.62, .54, .34), dirty=.75, tongue=(.34, .17, .17), flesh=(.34, .12, .11)),
    parts=[ear((1.04, 1.05, -1.3), .58, .44, (.46, .46, .37), (.34, .26, .22), tip=.2, lean=34, tuft=0., fur=.4)])

SET["alien_grey"] = dict(
    name="Alien (grey)", group="fantasy", quality="high", solid=[("ball", (0, 1.95, -1.45), (1.48, 1.45, 1.55), .1), ("bone", (0, -.2, -1.8), (0, -3.2, -2.4), .50, .70, .4), ("bone", (0, 1.0, -.95), (0, -.25, -.45), .85, .30, .5), ("ball", (0, .05, -.38), (.36, .30, .36), .2)],
    eye=dict(at=(.58, 1.30), size=1.58, yaw=26, open=(1.10, 1.32), tilt=32, colour=(.02, .02, .025), iris=89, pupil=60, liner=.03, bulge=.42, lid=(.26, .28, .28), gloss=1.4, shade=.5),
    nose=dict(at=(0, .6, .0), holes=(.05, .55), hole=(.026, .018)),
    mouth=dict(half=.30, smile=.02, lip=.03, colour=(.34, .35, .36)),
    skin=dict(colour=(.60, .64, .64), cover="skin", amount=.35, wet=.22, vary=.06, paint=[("blob", (.44, .48, .50), (0, 2.8, -1.2), (1.3, .7, 1.4), .7), ("blob", (.46, .48, .50), (.58, 1.30, -.2), (.55, .45, .6), .6)]),
    inside=dict(teeth="none", rows=(.05, .05), tongue=(.48, .42, .48), flesh=(.34, .28, .34)))

SET["insectoid"] = dict(
    name="Insectoid", group="fantasy", quality="medium", solid=[("ball", (0, 1.25, -1.35), (1.05, 1.05, 1.15), .1), ("bone", (0, -.2, -1.8), (0, -3.2, -2.4), .45, .70, .4), ("bone", (0, .9, -.6), (0, .0, .02), .52, .34, .3), ("bone", (.50, .42, -.35), (.34, -.10, .05), .17, .11, .08), ("bone", (0, -.18, -.5), (0, -.22, .0), .30, .18, .12)],
    eye=dict(at=(.72, 1.38), size=2.0, yaw=30, open=(1.10, 1.70), tilt=24, colour=(.52, .11, .06), iris=89, pupil=14, shape="none", liner=.06, bulge=.75, lid=(.07, .06, .03), gloss=1.3, shade=.5),
    nose=dict(at=(0, .7, .1), holes=(.06, .62), hole=(.0, .0)),
    mouth=dict(half=.42, smile=-.08, lip=.04, colour=(.09, .07, .03), hard=True, reach=.5),
    skin=dict(colour=(.27, .31, .10), cover="plates", size=.34, wet=.30, amount=.8, paint=[("blob", (.52, .42, .12), (0, .4, .1), (.40, .5, .6), .4), ("blob", (.10, .11, .05), (0, 2.1, -.9), (.5, .6, 1.), .5)]),
    inside=dict(teeth="needle", rows=(.13, .13), ivory=(.34, .24, .10), tongue=(.34, .36, .12), flesh=(.24, .28, .10), gum=(.18, .20, .07), dark=(.05, .05, .02)),
    parts=[horn([(.24, 2.10, -.6), (.48, 2.9, -.45), (.95, 3.55, -.6), (1.50, 3.75, -.9)], [.075, .06, .055, .045], (.16, .17, .07), (.08, .07, .04), rings=16, size=(32, 140)),
           tusk("u4", [(.10, .06, .0), (.26, -.16, .18), (.06, -.40, .26)], [.10, .08, .015], (.12, .09, .04))])

SET["werewolf"] = dict(
    name="Werewolf", group="fantasy", quality="medium", solid=canid(1.18, .62, .48, .46, .95) + [("bone", (.10, 1.62, -.25), (.75, 1.72, -.62), .17, .12, .2)], over=[("ball", (0, .60, .56), (.20, .14, .14), .08), ("bone", (.14, 1.12, -.05), (.18, .80, .30), .09, .08, .1)],
    eye=dict(at=(.46, 1.32), size=.80, yaw=10, open=(1., .92), tilt=18, sunk=.08, colour=(.98, .74, .12), iris=48, pupil=11, glow=.25, liner=.08),
    nose=dict(at=(0, .60, .66), pad=(.20, .14), colour=(.055, .05, .05), holes=(.11, .58), hole=(.065, .045), split=.8),
    mouth=dict(half=.56, smile=.08, lip=.055, colour=(.06, .04, .04)),
    skin=dict(colour=(.19, .155, .135), cover="fur", hair=.34, amount=1.3, paint=[("blob", (.34, .28, .24), (.35, .25, .2), (.4, .3, .6), .5), ("bald", (0, 1.1, .1), (.30, .5, .6), .5)]),
    inside=dict(teeth="fangs", rows=(.19, .16), tongue=(.60, .24, .25)),
    parts=[mane((1.75, 1.45, 2.1), (.13, .105, .09), (.30, .25, .22), centre=(0, .85), z=-1.6, wave=.20), ear((.84, 1.95, -1.1), 1.20, .68, (.16, .13, .115), (.36, .25, .22), tip=1., round_=.8, lean=26, turn=10, tuft=.8, tuft_colour=(.30, .25, .22))])

SET["minotaur"] = dict(
    name="Minotaur", group="fantasy", quality="medium", solid=hoofed(1.20, .58, .64, .48, .0, .62, .85) + [("bone", (.10, 2.02, -.30), (.80, 1.98, -.62), .19, .14, .2)], eye=dict(at=(.60, 1.62), size=.76, yaw=18, open=(1.05, .88), tilt=16, sunk=.04, colour=(.90, .30, .06), iris=50, pupil=17, glow=.25, liner=.08, white=(.58, .42, .34)),
    nose=dict(at=(0, .54, .50), pad=(.42, .23), colour=(.10, .075, .075), wet=.28, taper=.15, holes=(.27, .55), hole=(.11, .075), hole_tilt=28),
    mouth=dict(half=.60, y=-.04, smile=-.03, lip=.07, colour=(.12, .08, .08)),
    skin=dict(colour=(.27, .155, .095), cover="fur", hair=.16, amount=1.2, paint=[("blob", (.14, .08, .055), (0, 2.5, -.9), (.9, .6, .9), .5), ("blob", (.38, .26, .19), (0, .3, .5), (.62, .42, .5), .4)]),
    inside=dict(teeth="carnivore", rows=(.12, .12), ivory=(.82, .74, .54)),
    parts=[mane((1.45, 1.35, 2.1), (.12, .07, .05), (.25, .15, .10), centre=(0, 1.2), z=-1.7, wave=.16), ear((1.12, 1.85, -1.3), .85, .48, (.22, .125, .08), (.36, .23, .19), tip=.4, lean=100, turn=14, tuft=.4),
           horn([(.78, 2.40, -1.2), (1.60, 2.45, -1.05), (2.05, 2.95, -.70), (1.88, 3.65, -.50)], [.27, .24, .16, .03], (.42, .35, .28), (.08, .06, .06), rings=6),
           dict(type="horn", path=[(-.19, .42, .86), (-.22, .25, 1.00), (0, .15, 1.04), (.22, .25, 1.00), (.19, .42, .86)], radius=[.045, .045, .045], look=dict(colour=(.78, .60, .24), tip=(.78, .60, .24), wet=.9), both=False, size=(24, 80))])

SET["dragon"] = dict(
    name="Dragon", group="fantasy", quality="medium", solid=[("ball", (0, 1.25, -1.45), (1.02, .92, 1.15), .1), NECK, ("bone", (0, .95, -.7), (0, .36, .68), .56, .33, .3, (1.15, 1)), ("bone", (0, -.05, -1.1), (0, -.14, .58), .50, .24, .2, (1.7, 1)), ("bone", (.28, 1.55, -.30), (.86, 1.72, -.95), .15, .13, .15), ("ball", (.22, .56, .66), (.18, .15, .20), .12), ("bone", (.88, .55, -.75), (.60, .25, .0), .24, .16, .2)],
    eye=dict(at=(.60, 1.25), size=.88, yaw=26, open=(1.05, 1.), tilt=22, colour=(.98, .66, .06), iris=74, pupil=22, shape="slit", glow=.25, liner=.06, bulge=.55, lid=(.08, .03, .02)),
    nose=dict(at=(0, .5, .9), holes=(.20, .57), hole=(.075, .045), hole_tilt=30),
    mouth=dict(half=.66, smile=.14, power=2.6, lip=.04, colour=(.16, .05, .04)),
    skin=dict(colour=(.50, .10, .06), cover="scales", size=.16, wet=.16, amount=1.2, paint=[("blob", (.80, .58, .30), (0, -.42, .0), (.9, .36, 1.4), .25), ("blob", (.17, .04, .04), (0, 1.9, -1.), (.9, .8, 1.3), .6), ("blob", (.24, .05, .04), (0, .8, .3), (.16, .7, .9), .4)]),
    inside=dict(teeth="peg", rows=(.15, .14), tongue=(.56, .14, .14), flesh=(.46, .12, .10), ivory=(.90, .84, .66)),
    parts=[horn([(.58, 1.95, -1.1), (.90, 2.60, -1.45), (1.30, 3.20, -2.0), (1.45, 3.80, -2.2)], [.24, .19, .12, .03], (.34, .27, .20), (.12, .09, .08), rings=12), horn([(1.02, 1.25, -1.1), (1.50, 1.35, -1.5), (1.90, 1.65, -1.9)], [.15, .11, .02], (.34, .27, .20), (.12, .09, .08), rings=6, size=(40, 70)),
           horn([(.98, .55, -1.1), (1.38, .45, -1.45), (1.70, .55, -1.8)], [.12, .09, .02], (.34, .27, .20), (.12, .09, .08), rings=6, size=(40, 70)), horn([(0, .74, .62), (0, .98, .78), (0, 1.20, .74)], [.11, .08, .02], (.34, .27, .20), (.12, .09, .08), both=False, size=(32, 48)), tusk("u5", [(0, .04, .03), (.01, -.17, .05)], [.05, .035, .006])])

SET["reptilian"] = dict(
    name="Reptilian humanoid", group="fantasy", quality="high", solid=man(1.12, .13, .80, .22, .44, .06) + [("bone", (0, 1.9, -.25), (0, 2.8, -1.1), .09, .10, .2)], over=[("ball", (0, .66, .08), (.17, .09, .12), .12)],
    eye=dict(at=(.50, 1.20), size=1.02, yaw=10, open=(1., 1.05), tilt=14, colour=(.94, .80, .14), iris=70, pupil=22, shape="slit", liner=.05, lid=(.09, .12, .06)),
    nose=dict(at=(0, .64, .2), holes=(.075, .63), hole=(.04, .026), hole_tilt=40),
    mouth=dict(half=.58, smile=.05, lip=.04, colour=(.20, .26, .13)),
    skin=dict(colour=(.27, .42, .20), cover="scales", size=.12, wet=.13, paint=[("blob", (.66, .68, .40), (0, -.1, .2), (.52, .7, .6), .45), ("blob", (.13, .22, .10), (0, 2.4, -.9), (.9, .9, 1.2), .6), ("blob", (.15, .24, .11), (.50, 1.2, -.1), (.36, .28, .5), .5)]),
    inside=dict(teeth="needle", rows=(.09, .09), tongue=(.56, .24, .30), flesh=(.46, .22, .24)))

SET["gargoyle"] = dict(
    name="Gargoyle", group="fantasy", quality="high", solid=man(1.10, .23, .88, .28, .52, .16) + [("ball", (0, .22, -.08), (.60, .42, .44), .2)], over=[("ball", (0, .76, .20), (.17, .13, .17), .08), ("ball", (.18, .72, .10), (.15, .12, .14), .07), ("bone", (.14, 1.02, .02), (.30, 1.42, -.06), .08, .07, .1)],
    eye=dict(at=(.46, 1.22), size=.84, yaw=6, open=(1., .95), tilt=16, sunk=.10, colour=(.46, .45, .42), iris=40, pupil=8, white=(.50, .49, .46), lid=(.16, .155, .15), liner=.06, gloss=.15),
    nose=dict(at=(0, .72, .35), holes=(.13, .68), hole=(.075, .05), hole_tilt=-10),
    mouth=dict(half=.64, smile=.05, lip=.05, colour=(.24, .235, .22), wet=.02),
    skin=dict(colour=(.50, .49, .46), cover="stone", wet=.0, paint=[("blob", (.34, .38, .28), (.9, 1.9, -1.), (.5, .7, .9), .7), ("blob", (.28, .27, .25), (.46, 1.22, -.1), (.36, .28, .5), .5)]),
    inside=dict(teeth="fangs", rows=(.16, .14), ivory=(.60, .59, .55), tongue=(.34, .33, .31), flesh=(.25, .245, .23), gum=(.32, .31, .29), dark=(.055, .055, .05)),
    parts=[ear((1.02, 1.35, -1.25), 1.30, .72, (.48, .47, .44), (.36, .35, .33), tip=1., round_=.8, lean=48, turn=8, tuft=0., fur=.2), horn([(.46, 2.30, -.80), (.66, 2.80, -.60), (.92, 3.20, -.80)], [.20, .15, .03], (.46, .45, .42), (.40, .39, .36), rings=6, wet=.0)])

SET["skull"] = dict(
    name="Skull", group="fantasy", quality="medium", solid=[("ball", (0, 1.70, -1.45), (1.18, 1.25, 1.40), .1), ("bone", (0, -.2, -2.0), (0, -3.2, -2.5), .40, .6, .4), ("bone", (.08, 1.52, -.25), (.80, 1.48, -.60), .11, .10, .15), ("bone", (.62, .85, -.40), (1.05, .90, -1.1), .13, .12, .14), ("ball", (0, .33, -.52), (.62, .50, .55), .2), ("ball", (0, -.42, -.62), (.82, .44, .62), .2), ("ball", (0, -.62, -.16), (.36, .18, .20), .15),
        ("cut", (.46, 1.18, -.05), (.31, .29, .34), .10), ("cut", (0, .76, .02), (.13, .20, .22), .07), ("cut", (.94, .42, -.40), (.22, .32, .36), .2), ("bone", (.90, .62, -1.15), (.70, -.30, -.70), .13, .16, .12)],
    eye=dict(at=(.46, 1.18), size=.85, yaw=0, open=(1., 1.45), tilt=0, bulge=.3, colour=(.03, .02, .02), iris=89, pupil=60, white=(.03, .02, .02), liner=.10, lid=(.06, .045, .04), gloss=0., shade=1.),
    nose=dict(at=(0, .76, .0), holes=(.06, .74), hole=(.085, .17), hole_tilt=75),
    mouth=dict(half=.50, smile=.05, lip=.02, colour=(.40, .34, .25), wet=.02),
    skin=dict(colour=(.84, .78, .64), cover="bone", wet=.04, paint=[("blob", (.10, .075, .06), (.46, 1.18, -.35), (.34, .32, .32), .18), ("blob", (.09, .065, .05), (0, .76, -.30), (.15, .22, .28), .2), ("blob", (.42, .34, .24), (.88, .42, -.6), (.24, .34, .4), .5)]
        + [("blob", (.90, .85, .70), (x, .13, -.02 - .5 * x * x), (.062, .13, .3), .12) for x in (.065, .195, .32, .44)] + [("blob", (.88, .82, .66), (x, -.12, -.02 - .5 * x * x), (.055, .12, .3), .12) for x in (.055, .165, .275, .38)]
        + [("line", (.16, .11, .07), [(x, .02, -.5 * x * x), (x * 1.04, .22, -.5 * x * x)], .016, .05, True) for x in (.0, .13, .26, .385, .50)] + [("line", (.16, .11, .07), [(x, -.02, -.5 * x * x), (x * 1.04, -.20, -.5 * x * x)], .016, .05, True) for x in (.0, .11, .22, .33, .43)]),
    inside=dict(teeth="human", rows=(.02, .02), tongue=None, flesh=(.16, .11, .08), dark=(.03, .025, .02), ivory=(.84, .77, .58), gum=(.74, .66, .50)))

SET["robot"] = dict(
    name="Robot", group="fantasy", quality="medium", solid=[("box", (0, 1.45, -1.35), (1.08, 1.30, 1.20), .32, .05), ("bone", (0, -.2, -1.8), (0, -3.2, -2.2), .55, .65, .1), ("box", (0, 1.22, -.22), (.92, .36, .22), .12, .06), ("box", (0, .10, -.42), (.74, .44, .46), .16, .06), ("box", (.98, .55, -1.0), (.20, .50, .42), .10, .05), ("ball", (1.12, 1.25, -1.3), (.20, .34, .34), .04)],
    eye=dict(at=(.46, 1.22), size=.86, yaw=0, open=(1.05, 1.9), tilt=0, colour=(.30, .88, 1.), iris=50, pupil=18, inner=(.90, 1., 1.), glow=.8, white=(.05, .06, .07), liner=.07, lid=(.06, .065, .075), bulge=.35, gloss=.6, shade=.2),
    nose=dict(at=(0, .7, .1), holes=(.08, .72), hole=(.05, .018), hole_tilt=0),
    mouth=dict(half=.56, lip=.035, colour=(.10, .11, .12), wet=.5, hard=True, reach=.6),
    skin=dict(colour=(.54, .57, .61), cover="metal", amount=1., wet=.35, vary=.04, paint=[("blob", (.16, .17, .19), (0, 1.22, .0), (.86, .26, .35), .05), ("line", (.13, .14, .15), [(.0, 1.66, .0), (.96, 1.66, .0)], .020, .05, True), ("line", (.13, .14, .15), [(.0, 1.66, -.1), (.0, 2.8, -.6)], .020, .05, True), ("line", (.13, .14, .15), [(.76, .50, .0), (.76, -.3, .0)], .020, .05, True), ("line", (.84, .42, .08), [(.38, 1.85, .0), (.38, 2.5, -.2)], .05, 0, True), ("line", (.13, .14, .15), [(.0, .52, .0), (.74, .52, .0)], .018, .05, True)]),
    inside=dict(teeth="metal", rows=(.11, .11), tongue=None, flesh=(.10, .14, .17), gum=(.22, .24, .26), ivory=(.72, .76, .80), dark=(.03, .04, .05)),
    parts=[horn([(1.20, 1.50, -1.3), (1.30, 2.3, -1.3), (1.32, 3.1, -1.3)], [.055, .05, .05], (.30, .32, .35), (.86, .20, .10), wet=.6, size=(24, 80))])
