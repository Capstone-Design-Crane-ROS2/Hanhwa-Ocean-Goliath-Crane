"""Shared scene layout (metres, z up, ground at z = 0). See CONTRACT.md.

The crane spans the x axis and travels along y on two rails; the ship
being built lies along y between the legs.
"""
# crane (proportions of a large shipyard goliath crane, scaled to frame)
SPAN = 110.0                 # rail centre to centre
RAIL_X = (-SPAN / 2, SPAN / 2)
RIGID_LEG_X = -SPAN / 2      # rigid (fixed) leg
FLEX_LEG_X = SPAN / 2        # flexible (hinged) leg
GIRDER_BOTTOM_Z = 66.0       # underside of the main girder(s)
GIRDER_TOP_Z = 76.0          # top of the main girder(s): trolley rails here
GIRDER_LENGTH = 136.0        # overall, overhangs both legs
LEG_FOOT_Y = 16.0            # each leg's sill beam spans y in [-16, 16]
BOGIE_Y = 18.0               # outermost wheel bogies at |y| <= 18

# hooks: the upper trolley's two hooks share one lifting beam; the block
# hangs below it. Ropes run from the trolley (on top) to these points.
HOOK_X = -12.0
HOOK_Y = (-5.0, 5.0)
HOOK_Z = 46.0                # hook blocks (rope ends)
BLOCK_CENTER = (-12.0, 0.0, 32.0)   # hanging hull block, about 22 x 16 x 12
BLOCK_SIZE = (22.0, 16.0, 12.0)

# ship being built (on keel blocks) between the legs, along y
SHIP_X = 8.0                 # centreline
SHIP_Y = (-70.0, 10.0)       # hull is built from -y; open end at +y
SHIP_BEAM = 34.0             # breadth
SHIP_DEPTH = 22.0            # keel to deck edge
KEEL_Z = 1.6                 # on keel blocks

# the safety line our system draws: crane front on the ground
FRONT_Y = 34.0

# the round platform shown in the start screen
PLATFORM_R = 150.0
