"""Hand-tuned pixel-art ramps, dark -> light, hue-shifted (cool shadows, warm lights).

Every pixel of the map is an index into PALETTE; tiles are written as indexed PNG.
"""
import numpy as np


def hx(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


RAMPS = {
    # ground
    "meadow":   ["#2b4a3a", "#3b6440", "#527f45", "#6d9a4c", "#8db358", "#b0cb6e"],
    "lush":     ["#234536", "#2f5c3c", "#417645", "#58914d", "#74aa57", "#99c46a"],
    "hay":      ["#5b5a3a", "#7e7a44", "#a19a50", "#c2b65e", "#dccf78", "#eee39a"],
    "wheat":    ["#6a5236", "#8f6e3e", "#b48e4a", "#d2ad5c", "#e6c877", "#f4df9c"],
    "plough":   ["#3e2e2c", "#5a4234", "#77583e", "#93704c", "#ad885c", "#c6a272"],
    "garden":   ["#2e5040", "#3f6a46", "#55854c", "#70a052", "#91b95e", "#b6d17a"],
    "forest":   ["#16302a", "#1e3f2f", "#2a5134", "#38633a", "#4a7640", "#5e8a48"],
    "moor":     ["#3a4434", "#4f5a3c", "#667246", "#7f8a52", "#99a262", "#b4b878"],
    "reed":     ["#4a4a2e", "#686236", "#877c40", "#a6984e", "#c2b262", "#d8ca7e"],
    "orchard":  ["#2f4a36", "#3f633c", "#557e42", "#6e984a", "#8cb056", "#aac866"],
    "asphalt":  ["#2c2f3a", "#3a3e4a", "#4a4e5a", "#5c606b", "#6f737d", "#858890"],
    "pave":     ["#5a5660", "#726e74", "#8c8888", "#a6a29c", "#beb9ae", "#d4cfc2"],
    "plaza":    ["#4e4a4e", "#66615f", "#7f7a74", "#99938a", "#b2ab9e", "#cac2b2"],
    "gravel":   ["#5a4e48", "#726254", "#8a7864", "#a28e76", "#b8a48a", "#cdbba0"],
    "ballast":  ["#3c3634", "#4e4642", "#615750", "#756a5f", "#897e70", "#9d9282"],
    "rock":     ["#4a4a52", "#5e5e66", "#76767a", "#8e8e8e", "#a8a6a0", "#c2bfb6"],
    "sand":     ["#7a6648", "#977e56", "#b29766", "#c9ad78", "#dcc28e", "#ecd6a8"],
    "soil":     ["#2a1c1c", "#3d2a24", "#523a2c", "#684c36", "#7e6042", "#947452"],
    "clay":     ["#3a2a2a", "#56403a", "#72584a", "#8c705a", "#a48a6e", "#bca486"],
    # water
    "water":    ["#173055", "#1d3f6c", "#255182", "#2f6597", "#3d7cab", "#5596c0"],
    "shallow":  ["#2a5a7a", "#33708c", "#40889e", "#529fb0", "#6cb6c0", "#8ccbcc"],
    "pool":     ["#1e6a8a", "#2a86a2", "#3aa2b8", "#56bccb", "#7ad2da", "#a6e6e8"],
    "foam":     ["#7fb4c8", "#9ec8d6", "#bcdbe2", "#d6eaee", "#e8f4f4", "#f6fbfb"],
    # trees
    "decid":    ["#142a22", "#1d3d2a", "#2a5432", "#3a6c38", "#518540", "#6c9e4a", "#8ab656"],
    "conifer":  ["#0f2422", "#16322a", "#1f4232", "#2a5439", "#376643", "#47784c", "#5a8a56"],
    "fruit":    ["#1f3a28", "#2c5030", "#3c6838", "#528240", "#6c9a48", "#89b252", "#a8c86a"],
    "trunk":    ["#2a1c18", "#3e2a20", "#563a2a", "#6e4c34"],
    # roofs
    "r_red":    ["#3e1c1e", "#5a2622", "#7a3426", "#9a442c", "#b85a36", "#cf7646", "#e2955e"],
    "r_brown":  ["#2e1e1e", "#432a26", "#5a3a2e", "#724c38", "#8a6044", "#a27652", "#b98e66"],
    "r_slate":  ["#1e2028", "#2a2d36", "#383c46", "#484c58", "#5a5e6a", "#6e727e", "#868a94"],
    "r_light":  ["#4e4c50", "#64625f", "#7c7a74", "#94918a", "#aca89e", "#c4bfb2", "#dad4c6"],
    "r_green":  ["#22362a", "#2e4630", "#3c5836", "#4e6c3e", "#628048", "#789454", "#90a862"],
    "r_copper": ["#1e3a3a", "#285048", "#346656", "#447c66", "#589478", "#70ac8c", "#8ec4a2"],
    "r_glass":  ["#1c2a3a", "#26384c", "#32485e", "#405a72", "#506e86", "#64849a", "#7c9cb0"],
    "r_solar":  ["#141a2e", "#1c2440", "#243052", "#2e3c62", "#3a4a74", "#4a5c86", "#5e7098"],
    "r_white":  ["#5a5a5e", "#747476", "#8e8e8c", "#a8a6a2", "#c2bfb8", "#dad6cc", "#eeeae0"],
    # walls
    "w_white":  ["#4e4a50", "#6e6a6c", "#8e8a88", "#aca8a2", "#c8c3ba", "#e0dbcf", "#f2eee2"],
    "w_cream":  ["#4e4640", "#6e6252", "#8e8064", "#ae9e7a", "#cab892", "#e2d2ac", "#f2e6c6"],
    "w_ochre":  ["#4a3a2e", "#6a5236", "#8c6c40", "#ac884e", "#c8a462", "#dec07c", "#eed69a"],
    "w_salmon": ["#4a3234", "#6a443e", "#8c5a4c", "#ac745e", "#c88e74", "#dea88e", "#eec2a8"],
    "w_grey":   ["#383a42", "#4c4e56", "#62646a", "#7a7c80", "#929496", "#aaaca8", "#c2c2ba"],
    "w_green":  ["#34403a", "#46564a", "#5a6c5a", "#70846c", "#88987e", "#a0ae94", "#b8c4aa"],
    "w_blue":   ["#2e3644", "#3e4a5a", "#506072", "#647688", "#7a8c9c", "#92a2b0", "#aab8c4"],
    "w_wood":   ["#22160f", "#33221a", "#463024", "#5a402e", "#6e5038", "#846244", "#9a7452"],
    "w_brick":  ["#3a1e1c", "#542822", "#70362a", "#8a4632", "#a25a3e", "#b8704c", "#cc8a62"],
    "w_conc":   ["#3e4044", "#52545a", "#686a6e", "#7e8084", "#96989a", "#aeb0ae", "#c6c6c2"],
    "w_glass":  ["#182434", "#223246", "#2e4258", "#3c546c", "#4c6880", "#607e94", "#7896aa"],
    # details
    "window":   ["#121822", "#1c2634", "#2a3a4e", "#3e5670", "#5a7892", "#86a4ba"],
    "shutter":  ["#1e3426", "#2a4a32", "#3a6440", "#4e7e4e"],
    "blue":     ["#0a2a4e", "#0e3c6c", "#12508e", "#1a64ae", "#3a82c4", "#6aa4d8"],
    "white":    ["#a8acb4", "#c4c8cc", "#dcdee0", "#eceeee", "#f8f8f6", "#ffffff"],
    "ink":      ["#120e10", "#1c1618", "#261e20", "#30282a"],
    "wood":     ["#2e1e16", "#46301e", "#5e4228", "#785634", "#926a42", "#ac8052"],
    "rail":     ["#1a1a1e", "#2c2c32", "#44444a", "#5e5e64", "#8a8a8e"],
    "paper":    ["#ffffff"],
    # landmark details, appended so earlier palette indices stay put
    "w_stone":  ["#45464c", "#5c5d62", "#74747a", "#8c8c8e", "#a4a39f", "#bcbab2", "#d2d0c6"],
    "w_shutw":  ["#626266", "#8a8a88", "#b6b6b2", "#d8d8d2"],
    "w_shutg":  ["#3a3634", "#524c48", "#6c645e", "#857c74"],
    "court":    ["#5c2c24", "#7c3a2c", "#9c4a34", "#b85c40", "#cc7050", "#dc8868"],
    # Coop City Zug: frosted white glass, stainless steel mesh, the orange-red lettering
    "w_frost":  ["#4c565c", "#69757a", "#8a979a", "#abb8b9", "#c9d4d2", "#e0e9e6", "#f1f7f4"],
    "w_mesh":   ["#33373d", "#454a51", "#5a6067", "#70777e", "#878e94", "#9fa6aa", "#b7bdbe"],
    "sign":     ["#6e2010", "#9c3218", "#c84620", "#e4602a", "#f38448"],
    # Kloster Frauenthal: the church's near-black brown tiles, the red-painted turrets and dormer cheeks
    "r_maroon": ["#1a1214", "#26191b", "#332123", "#40292a", "#4e3332", "#5e3e3b", "#704a45"],
    "w_crimson": ["#3a1418", "#521a1e", "#6c2124", "#862829", "#9e2f2c", "#b43e36", "#c85446"],
    # Zugersee cross-section: the dark hypolimnion below 60 m, and the grey laminated lake silt under the bed
    "lakedeep": ["#060d1a", "#0a1424", "#0e1b30", "#13233d", "#172b49"],
    "silt":     ["#2c2e2c", "#3b3d39", "#4b4d47", "#5c5e56", "#6e7066", "#818377"],
    "w_sign":   ["#0a2418", "#0e3320", "#11432a", "#145435", "#196640", "#21794d", "#2d8d5c"],
    "w_signb":  ["#0a1a33", "#0e2444", "#123056", "#173d69", "#1d4a7c", "#265a8f", "#336ca2"],
    # sports grounds: artificial turf, blue tartan (Herti athletics track), yellow pitch lines
    "turf":     ["#123a24", "#18502c", "#1f6634", "#287c3c", "#349246", "#46a854"],
    "tartan":   ["#14284e", "#1a3866", "#224a82", "#2e5e9e", "#3e74b8", "#5a8cce", "#7aa6de"],
    "yline":    ["#6a5a14", "#8a7618", "#ac941e", "#c8ae2a", "#dcc440", "#ecd860"],
    # extensive green roofs (sedum, olive-brown) and weathered grey timber slats
    "r_sedum":  ["#2a2a1c", "#383724", "#47452c", "#575334", "#68623e", "#7a724a", "#8c8458"],
    "w_slat":   ["#36332f", "#4a4640", "#5e5952", "#746e64", "#8a8274", "#a09686", "#b6ac9c"],
    # the trompe-l'oeil colour fields of the Katastrophenbucht gallery (Cogliatti, 1998)
    "p_yellow": ["#5a4410", "#866818", "#b08c1c", "#d0a91a", "#e2c236", "#efd860"],
    "p_orange": ["#5a2410", "#86381a", "#b24e24", "#d6632f", "#ea8450", "#f2a674"],
    "p_magenta": ["#4a2032", "#6c2e48", "#94435e", "#b45a78", "#c46c87", "#d890a6"],
    "p_violet": ["#140f3e", "#1c1758", "#232070", "#27288f", "#413da1", "#6662bc"],
    "p_blue":   ["#082040", "#0a3466", "#0a4888", "#055caa", "#0767b8", "#3a8ad0"],
    "p_lblue":  ["#24405c", "#36597c", "#4c739c", "#6290bc", "#78a7d1", "#9cc2e2"],
    "p_teal":   ["#0c3a3a", "#12544f", "#1a6e66", "#24897e", "#36a496", "#56bcac"],
    # facades of sites.GRID (appended, so the earlier palette indices stay)
    "w_gold":   ["#463a2a", "#625238", "#806a48", "#9e845a", "#b89e70", "#ceb488", "#e0c8a0"],
    "w_dark":   ["#141619", "#1b1e22", "#23272c", "#2c3137", "#363c43", "#424951", "#50575f"],
    "w_petrol": ["#0e2226", "#143036", "#1c3f46", "#254f57", "#30606a", "#3e737d", "#4f8690"],
    "w_aqua":   ["#3c4a4e", "#52646a", "#6a8086", "#829ca0", "#9cb6b8", "#b6cccc", "#cee0de"],
    "g_cyan":   ["#1c3640", "#264c58", "#326472", "#427e8c", "#5a9aa6", "#7cb6be", "#a4d2d6"],
    "g_oxblood": ["#1a0a0c", "#260e12", "#341418", "#441a1e", "#562226", "#6a2c2e", "#80383a"],
    "w_larch":  ["#3e2c1e", "#5a4028", "#785634", "#946e44", "#ae8656", "#c49e6c", "#d8b688"],
}

PALETTE = []
BASE = {}
LEN = {}
for name, cols in RAMPS.items():
    BASE[name] = len(PALETTE)
    LEN[name] = len(cols)
    PALETTE.extend(hx(c) for c in cols)
assert len(PALETTE) <= 1024, len(PALETTE)
PAL = np.array(PALETTE + [(255, 255, 255)] * (1024 - len(PALETTE)), np.uint8)
RAMP_NAMES = list(RAMPS)
RAMP_ID = {n: i for i, n in enumerate(RAMP_NAMES)}
RAMP_BASE = np.array([BASE[n] for n in RAMP_NAMES], np.int32)
RAMP_LEN = np.array([LEN[n] for n in RAMP_NAMES], np.int32)
PAPER = BASE["paper"]


def nearest_ramp(rgb, names):
    """Pick the ramp (among names) whose middle-to-light tones best match an observed colour."""
    rgb = np.asarray(rgb, float)
    best, bd = names[0], 1e18
    for n in names:
        cols = np.array([hx(c) for c in RAMPS[n]], float)
        d = ((cols - rgb) ** 2).sum(1).min()
        if d < bd:
            best, bd = n, d
    return best


if __name__ == "__main__":
    print(len(PALETTE), "colours")
