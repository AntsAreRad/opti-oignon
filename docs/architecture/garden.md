# The garden

The garden is the place the componion lives in: a sky, a plot of eight metres by
six, its ground and what grows and moves there. Its engine is `rust/hortus`,
inside the native core (`scripts/build_oo_core.sh`); `opti_oignon/hortus` asks
it, and the garden's page shows it. Where the core is not built the page keeps
its drawings and says nothing of a day.

Until something is sown there is one garden, the same for everybody. It opened
on 1 January 2026 and has lived every day since, so it follows from the date
alone: nothing is stored, nothing is fetched, and nothing of the person or the
machine enters it.

## What it promises

- **Whole numbers and addressed draws.** No float, no clock, no file, no
  network in the engine. Each chance is drawn at an address (who, where, when),
  so no draw moves another.
- **A visit changes nothing.** What is seen at an hour is the beginning of the
  day as it will be told (GV2, JL1).
- **No water is made or lost**, to the micrometre: what fell is held, breathed
  out, drunk, drained or run off (GV1).
- **Exact within one version of the engine.** The componion is replayed from its
  birth and has a second engine to check it. The garden is a state carried on by
  one engine; only its sky has a twin (`opti_oignon/hortus/sky.py`), because the
  componion drinks from it.

## The plan

Everything that grows is drawn once from the garden's seed, under a few rules
(GZ1): a wood beyond the pole fence only, along all of it or behind the corner
far from the onion; oaks, a mixed wood or ashes, with a conifer in each so that
no winter is bare; a hedge with a hazel in it and never the same shrub three
times running; an apple tree in the hedge's line and an elder on the onion's
side of it; nothing over the onion's bed nor a metre round it. The onion grows
at one end of the row of beds, and the plan is turned over with it.

A ginkgo is never in the plan. On any day one may come up from a seed a crow let
fall, in three years of two hundred, two at most in a plot, out of the onion's
sun (GZ4). It stays gold until the first hard frost and then drops its leaves
within some days. Its height by age is estimated.

## The sky

`tables/sky_v1.json` holds the habits of the days 1988 to 2020 at Potsdam, from
the open data of the Deutscher Wetterdienst (CC BY 4.0), computed by
`scripts/hortus_author_sky.py`. No real day is in it. From them come each day's
rain and its hours, snow, warmth, cloud, wind, sun, thunder, hail, dew, frost
and fog. Against the real days, over 120 simulated years: each month's rain
within 18 %, its wet days within 5 in 100, its mean warmth within 0.9 degrees
(JV5). Two habits are known to be short: snow lies fewer days in January and
February than it does there, and dry spells of twenty days are rarer.

The moon is the real one, within an hour and a half (JV6). It gives light to
look by and changes nothing else.

## The ground

Every square of 25 cm keeps the water on its leaves, its snow, its puddle, the
water of three layers of soil down to one metre, and the warmth at 2, 10 and
30 cm. An hour is a step.

- The soil's room and the plants' thirst are FAO-56's for a sandy loam; the
  air's thirst is Hargreaves's.
- Light reaches a square through the crowns above it, by the sun's height and
  how far out their leaves are that day.
- A square offered more rain than it can drink keeps a puddle, which runs to its
  lowest neighbour and out by the front of the plot. A flood is nothing else.
- The soil's warmth follows the air's with a lag for each depth, fitted on the
  same station.

## The year

`tables/year_v1.json` says how much warmth opens each plant: the sum, above a
base, from a day of the year. The laws were fitted by
`scripts/hortus_author_year.py` on the dates of the Deutscher Wetterdienst's
field observers within 55 km of Potsdam, 1961 to 2024 (CC BY 4.0). Fitted on the
odd years and read on the even ones, they miss the real day by 2 to 8 days where
a calendar misses it by 5 to 22. In the garden's own years each plant opens, on
average, within 3 days of the real ones (GY1). So a mild February opens the
hazel in January, and a cold April holds the apple tree back.

- A warm end of summer keeps the leaves a few days longer.
- Frost takes the apple's blossom by the night's low: a tenth at -2.2 degrees,
  nine tenths at -3.9. At Potsdam it did so in one spring of 33.
- Bees fly by day, from twelve degrees, without rain or strong wind; what they
  could not visit sets no fruit.
- An old apple tree rests after a heavy crop.
- Apples come down from the end of summer and feed blackbirds and crows; the
  elder's berries are the blackbirds'.

None of the year is stored: it follows from the sky. **Estimated:** the first
leaves of the elder and the hazel, the bees' reach, the size of a crop, how
strongly the tree rests, and what fruit is worth to a bird.

## The first life

| What | What it reads | What it changes |
|---|---|---|
| Grass | light, water, warmth | shades its own foot, falls as litter; sleeps brown in a drought |
| Moss | damp, shade, thin grass | the room left to the grass |
| Earthworms | the soil's water and warmth, rain, litter | pull the litter down, feed the birds |
| Blackbirds, a pair | hunger, worms at the surface, rain, a crow near | take worms |
| Crows, a pair | the same, and how new the onion's stake is | take worms, send the blackbirds off |
| Black garden ants | the soil's warmth, showers, their stores, the aphids | keep the aphids, kill a queen that digs near |
| Aphids of the elder | the season, warmth, crowding, heavy rain | feed the ants and the ladybirds |
| Seven-spot ladybirds | how many aphids there are, ants on the shoots | eat aphids |

Nothing in it is a scene written beforehand. A crow keeps well away from the
onion's stake and comes nearer over the seasons. A bird that dies is replaced by
another, some weeks later.

**Ants.** A nest is a queen, her brood, her workers and their stores. On a warm,
still afternoon after rain the winged ones fly, and queens come down to dig for
three quarters of an hour. At each quarter she may give up (0.5 in 100), be
taken by a bird within reach (20) or found by the workers of an old nest (15);
a downpour clears the lawn and she is left alone. So nearly all succeed alone,
about half beside a bird, nearly all in a cloudburst (GI2), and few of their
nests see a second spring. A nest outlives its queen by a year or two, then
leaves the ground to another (GI3).

**The elder's three.** Aphids hatch as the elder opens, grow by the warmth, and
fall after midsummer when the shoots harden and the winged ones leave; some pass
the summer on the roots of the dock and come back to lay in autumn. Ladybirds
follow them and ants keep the ladybirds off, so each changes how many there are
(GI4).

**With a source:** the use of water, growth by the light caught (Monteith 1977),
thirteen earthworms a square metre (Darwin 1881), the share of grown blackbirds
and crows that see the next year (BTO), lawns asleep four to six weeks without
lasting harm; the weather of the ants' flight (Hart 2018), their trail (Beekman,
Sumpter and Ratnieks 2001), six weeks from egg to worker, the aphids' summer
fall (Karley 2004). **Estimated, and to be watched:** everything else, first of all
the birds' appetite, how often they come, and how fast a crow gets used to the
stake; then how often a queen lands, and how many ladybirds pass.

## The wild side

Nobody planted these. Each is a small number of figures kept with the garden and
read by the others.

| What | What it reads | What it changes |
|---|---|---|
| Eleven flowers, in patches | the year's warmth, the mower and the scythe, their own seeds, who visited them | feed the insects, sow themselves or die out |
| Honeybees, bumblebees, mining bees, hoverflies | the open flowers, warmth, rain, wind | visit, so that seed is set; a bumblebee nest grows or fails by it, and a bank of mining bees by the hours it could fly with something open; the young of hoverflies eat aphids |
| Mushrooms | the rain of the week before, warmth, how damp the ground is | nothing: the litter keeps its one rate; they never come on the onion's bed nor within a metre and a half of the apple tree, and are never a sign of a fault |
| The hedgehog | the night, warmth, damp, worms, snails | takes worms and snails, sleeps the winter |
| The song thrush | the light, the damp, the snails | breaks snails on its stone, and leaves the shells |
| Glow-worms | the warm dry nights of early summer | nothing |
| Seedlings | the parents that stand near; the wind's or a bird's; the light | go under the mower and the scythe; one that lasts in the hedge is cut back with it, a metre and a half high |

- **Heredity.** A flower has three genes with two copies each, when it opens, how
  tall it is and whether it is pale; a patch keeps the share of each in its
  plants. Eight copies found a new patch, one in two hundred changed, so a small
  bank drifts and a pale one may be all pale in time (WF3, WF4). A pale flower needs two
  pale copies. A bird has one gene of boldness, one copy from each of its
  parents (WG2).
- **The mower's flowers.** Daisies, clover and selfheal flower again after the
  lawn is cut; what stands in the long grass goes with the scythe.
- **Her young.** Some autumns two or three follow the hedgehog for ten nights,
  then go their own way. She is never out by day, and how many follow her never
  falls (WH1-WH3).
- **The hour.** What the page tells at an hour is what the whole day tells of the
  hours before it, and nothing still to come (WG3).

**With a source:** the dates of the snowdrop and the dandelion (the observers'
of The year), mushrooms from late summer with rain and warmth (Kauserud and
others 2008), the months of the sulphur tuft. **Estimated, and to be watched:**
the rain a troop needs (15 mm in a week), how far a visitor flies, the size of a
nest, how often the hedgehog passes, how many snails there are, the strength of
each gene.

## The onion's year

The onion has its own bed and its own year (`src/onion.rs`, ON1). It wakes in
March, or in a cold year in April, when the earth is over five degrees, puts up
a leaf for every seventy degree days over five, up to nine, and fills its bulb
when the days pass fifteen hours and a half. Then its leaves lie down and dry in
three weeks, it rests, and puts up new ones when the end of the summer is cooler
and moist. From the first of December it sleeps, and the winter takes its leaves
little by little. A bulb large enough that has had sixty cold days flowers
instead of filling, a stem in May and a ball of flowers about the first of June,
and is smaller for it: the next year it fills again, so that it flowers every
other year. A garden opens with a bulb too small to flower, and has its first
flowers in its second year. It has no illness and no death.

It reads its bed's water and warmth and changes nothing: with another onion the
garden is the same garden, number for number (ON2).

**With a source** (Brewster 2008): leaves by warmth, bulbs by the length of the
day, the leaves' lying down, the rest, flowers after cold for a bulb large enough.
**Estimated, and to be watched:** the numbers between.

## The beetle's line

`opti_oignon/hortus/almanac.py` holds the lines, each beside the fact it stands
on. One is said only while its fact is true and has already happened, never on
two days running, and no model writes any of it (JD1-JD4). He never speaks to
the person. On the page he says it when he is asked: a click on him, or on his
name in the list, and it comes up at the foot of the plot (GM7).

## The drawing

`rust/hortus_view` draws the plot from its plan and its year, 208 pixels by 218,
in 10 to 20 ms, with open air all around it so that no crown is cut
(VW8): the leaf of each tree, the blossom, the apples, what lies on the grass, by
day and by night. It decides nothing about the garden: it reads the
engine, and only where the stone, the bath or the small plants stand is its own,
drawn from the garden's seed until nothing crowds (VW4). The approved drawings
of the four seasons are held to the pixel (VW1), and one night never changes
more than a small part of the picture (VW2).

`/api/garden/life` gives the picture beside the numbers (JL10): a PNG, a box for
each thing in it, and which of its pixels are open ground. The page lays the
living ground over those (`frontend/src/lib/garden/ground.ts`): the wet earth,
the sleeping grass, the snow, the ants, the birds.

The wild side is drawn where it is (`src/wild.rs`, VW5, VW7): each patch on its
square, as open as it is, its pale plants pale; the insects at it; the hedgehog
where she walks that quarter of an hour. The sketch keeps flowers of its own,
which only the approved drawings show.

By night the moon is the true one: its phase, lit on its own side, in the air
beside the wood (JL12, JL13). The stars go down to the foot of the page
(GM8). By night the sky behind them is drawn by the page
(`frontend/src/lib/garden/sky.ts`): blue dots that thin out into the ground along
a soft, uneven arc (GM9). On the light page the garden stands on charcoal (GM10).

The ground cut open is the engine's too (`src/below.rs`), 428 pixels by 375 in
4 to 5 ms. Its earth is as wet and as warm as the garden's, layer by layer: pale
and cracked when it is dry, dark when it is soaked, with frost as deep as the cold
has gone (VB1, VB2). What lives there is where the garden has it (VB3): the worm
at the bottom of its burrow in the cold and in the dry, the ants' young in the
warm rooms near the grass and the whole nest in the deep ones in winter (VB4), a
young queen shut in alone, the mining bees' cells, the hedgehog under her leaves
from her first night of winter to her last.
Each leaf is drawn from its own place, so that one that falls moves no other
(VB5). `/api/garden/life` gives it as `below`, and the page says its water, its
warmth and who lives in it in words (JL14). One metre of earth is not to scale
with the trees over it, and its birds and its hedgehog stand where the drawing has
room, not on their squares.

Through the window it is the same plot again, from the house's side
(`src/window.rs`): its own wood, hedge and apple tree in their place and their
leaves of the day, its grass square by square, the flowers that are open and who
is on the lawn (VG1, VG5), with the rain or the snow of that quarter of an hour
(VG3). It is drawn in the few pale tones of things far away, and only the glass:
the page lays the frame, the sill and what stands on it over it
(`frontend/static/garden/frame/`), and a name on the sill is found before what is
behind it (JL15). The country behind the wood is a drawing. The low branch is that
of the section's apple tree, drawn alone (VB7).

The four views share their rules, so that none denies another (`tests/agree.rs`):
the same snow whitens them (VA1), the worms are out where the engine's are (VA2),
the ants are awake in the hour some are out (VA3), fog keeps to its hours of the
morning (VA4), a crown has one colour a day (VA5), and a flower, a seed head, a
mushroom and the bees' heap are shown by one rule (VA6).

The onion is the approved drawing dot for dot when its leaves are up and its bulb is
whole; its year shortens its hat, turns it to straw and lays it aside, narrows its
bulb, and puts up its stem (`src/gnome.rs`, VO1, VO2). It is out in its bed, so its
little house on the sill is empty.

The beetle is outside the reckoning: no creature meets it, and nothing of it is
kept. What it does is worked out from the hour (`gnome::beetle`, VO3). On a dry
day over ten degrees it rolls its ball in a straight line along the path, and is
back at the gate before the dark. It waits where it is in the rain, and on a
clear night, when the page is drawn by night, climbs on its ball, as dung
beetles do to take their bearings (Baird and others 2012; Dacke and others
2013). When the earth at ten centimetres is under eight degrees it is below with
its ball, in every view at once (VO4).

**Still only drawn:** the room, the fence and its ivy. What the low branch will
say of this PC is said in drawings beside it, and the tree says none of it yet. Where the engine is not
built the page shows a summer drawing of the same garden (`examples/still.rs`).
